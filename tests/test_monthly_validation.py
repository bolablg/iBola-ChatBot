"""Exercise the workflow's actual preflight JavaScript with paginated API fixtures."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/deploy.yml"
NOW = "2027-02-01T03:00:00Z"
RECENT = "2027-01-20T06:00:00Z"
CUTOFF = "2027-01-02T03:00:00Z"
OLD = "2027-01-02T02:59:59Z"
HARNESS = r"""
const fs = require('node:fs');
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
Date.now = () => Date.parse(input.now);
const outputs = {}, calls = [], summaries = [];
const core = {
  setOutput: (key, value) => { outputs[key] = value; },
  summary: {
    addRaw(text) { summaries.push(text); return this; },
    async write() {}
  }
};
const github = {
  rest: { actions: { listWorkflowRuns: 'runs', listJobsForWorkflowRun: 'jobs' } },
  paginate: {
    async *iterator(endpoint, params) {
      calls.push({ endpoint, params });
      if (input.apiError) throw new Error('API unavailable');
      const pages = endpoint === 'runs' ? input.runs : input.jobs[params.run_id];
      for (const data of pages || []) yield { data };
    }
  }
};
const context = { eventName: input.event, repo: { owner: 'owner', repo: 'repo' } };
const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', 'core', input.script)(github, context, core);
    console.log(JSON.stringify({ outputs, calls, summaries }));
  } catch (error) {
    console.log(JSON.stringify({ outputs, calls, error: error.message }));
  }
})();
"""


def run_record(run_id=1, **overrides):
    return {
        "id": run_id,
        "event": "push",
        "head_branch": "main",
        "updated_at": RECENT,
        **overrides,
    }


def deploy_job(completed_at=RECENT, promotion_conclusion="success", **overrides):
    return {
        "name": "deploy",
        "conclusion": "success",
        "steps": [
            {
                "name": "Promote canary to full traffic",
                "status": "completed",
                "conclusion": promotion_conclusion,
                "completed_at": completed_at,
            }
        ],
        **overrides,
    }


def execute_preflight(runs, jobs, event="schedule", api_error=False):
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is required to test the GitHub Actions preflight")
    workflow = yaml.safe_load(WORKFLOW.read_text())
    script = workflow["jobs"]["scheduled-validation"]["steps"][0]["with"]["script"]
    result = subprocess.run(  # nosec B603: fixed Node harness, local fixture input
        [node, "-e", HARNESS],
        input=json.dumps(
            {
                "script": script,
                "now": NOW,
                "event": event,
                "runs": runs,
                "jobs": jobs,
                "apiError": api_error,
            }
        ),
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "job,expected",
    [
        (deploy_job(), "true"),
        (deploy_job(CUTOFF), "true"),
        (deploy_job(OLD), "false"),
        (deploy_job("2027-02-01T03:00:01Z"), "false"),
        (deploy_job(None), "false"),
        (deploy_job("invalid"), "false"),
        (deploy_job(promotion_conclusion="failure"), "false"),
        (deploy_job(promotion_conclusion="skipped"), "false"),
        (deploy_job(steps=[]), "false"),
        (deploy_job(name="lint-and-test"), "false"),
        # Release creation can fail after traffic has already moved to production.
        (deploy_job(conclusion="failure"), "true"),
    ],
)
def test_eligibility_uses_successful_promotion_time(job, expected):
    result = execute_preflight([[run_record()]], {"1": [[job]]})
    assert result["outputs"]["run"] == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_branch": "staging"},
        {"event": "pull_request"},
        {"event": "workflow_dispatch"},
        {"updated_at": OLD},
    ],
)
def test_unrelated_or_old_runs_do_not_enable_evaluations(overrides):
    result = execute_preflight([[run_record(**overrides)]], {"1": [[deploy_job()]]})
    assert result["outputs"]["run"] == "false"
    assert all(call["endpoint"] != "jobs" for call in result["calls"])


def test_pagination_and_old_run_reruns_are_checked():
    result = execute_preflight(
        [
            [run_record(updated_at=OLD)],
            [run_record(2, created_at="2026-10-01T00:00:00Z", conclusion="failure")],
        ],
        {"2": [[deploy_job(OLD)], [deploy_job()]]},
    )
    assert result["outputs"]["run"] == "true"
    runs, jobs = result["calls"]
    assert runs["params"] == {
        "owner": "owner",
        "repo": "repo",
        "workflow_id": "deploy.yml",
        "per_page": 100,
    }
    assert jobs["params"]["filter"] == "all"
    assert jobs["params"]["run_id"] == 2


def test_no_deployment_passes_without_running_evaluations():
    result = execute_preflight([[]], {})
    assert result["outputs"]["run"] == "false"
    assert "no production deployment" in result["summaries"][0]
    assert "error" not in result


def test_manual_validation_bypasses_history_lookup():
    result = execute_preflight([], {}, event="workflow_dispatch", api_error=True)
    assert result["outputs"]["run"] == "true"
    assert result["calls"] == []


def test_api_errors_fail_instead_of_passing_as_no_deployment():
    result = execute_preflight([], {}, api_error=True)
    assert result["error"] == "API unavailable"
    assert "run" not in result["outputs"]


def test_both_monthly_jobs_depend_on_preflight_without_changing_deploy_gates():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert {schedule["cron"] for schedule in triggers["schedule"]} == {
        "0 3 1 * *",
        "0 6 1 * *",
    }
    jobs = workflow["jobs"]
    assert jobs["scheduled-validation"]["permissions"] == {"actions": "read"}
    for name, cron, validation in (
        ("nightly-eval", "0 3 1 * *", "full"),
        ("weekly-prod-smoke", "0 6 1 * *", "production_smoke"),
    ):
        job = jobs[name]
        assert job["needs"] == "scheduled-validation"
        assert "needs.scheduled-validation.outputs.run == 'true'" in job["if"]
        assert f"github.event.schedule == '{cron}'" in job["if"]
        assert f"inputs.validation == '{validation}'" in job["if"]
    assert jobs["deploy"]["needs"] == [
        "lint-and-test",
        "eval-gate",
        "archive-storage",
    ]
