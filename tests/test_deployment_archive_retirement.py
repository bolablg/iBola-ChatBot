"""Production deploys remove retired archive dependencies before startup."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.mark.parametrize("langfuse_available", [True, False])
def test_deployment_removes_retired_archive_configuration(tmp_path, langfuse_available):
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/deploy.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["deploy"]["steps"]
        if step.get("name") == "Deploy canary revision (no traffic)"
    )
    capture = tmp_path / "deployment.json"
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:3] == ['secrets', 'describe']:\n"
        "    sys.exit(int(os.environ['SECRET_DESCRIBE_EXIT']))\n"
        "Path(os.environ['DEPLOY_CAPTURE']).write_text(json.dumps(sys.argv[1:]))\n"
    )
    gcloud.chmod(0o700)
    script = step["run"].replace("${{ github.repository }}", "bolablg/iBola-ChatBot")
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "DEPLOY_CAPTURE": str(capture),
        "SECRET_DESCRIBE_EXIT": "0" if langfuse_available else "1",
        "HANDOFF_ENABLED": "true",
        "GCP_PROJECT": "test-project",
        "GDRIVE_FOLDER_ID": "test-folder",
        "DATA_PATH": "data",
        "DB_PATH": "chroma_db",
        "REDIRECT_LOG_SHEET_ID": "test-sheet",
    }
    subprocess.run(["bash", "-euo", "pipefail", "-c", script], env=env, check=True)
    args = json.loads(capture.read_text())

    def values(flag):
        result = []
        for index, arg in enumerate(args):
            if arg == flag:
                result.extend(args[index + 1].split(","))
            elif arg.startswith(flag + "="):
                result.extend(arg.split("=", 1)[1].split(","))
        return result

    assert args[:3] == ["run", "deploy", "ibola-chatbot"]
    assert "--no-traffic" in args
    removed_secrets = set(values("--remove-secrets"))
    assert "ARCHIVE_IDENTITY_KEY" in removed_secrets
    assert removed_secrets == {
        "ARCHIVE_IDENTITY_KEY",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    } | (
        set()
        if langfuse_available
        else {"LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL"}
    )
    assert set(values("--remove-env-vars")) == {
        "ARCHIVE_STORAGE_BACKEND",
        "ARCHIVE_BUCKET",
        "ARCHIVE_PREFIX",
        "ARCHIVE_PROJECT_ID",
        "ARCHIVE_CREDENTIALS_PATH",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
    }
    assert {"ARCHIVE_ENABLED=false", "ARCHIVE_SESSION_ENABLED=false"} <= set(
        values("--update-env-vars")
    )
    updated_env = dict(value.split("=", 1) for value in values("--update-env-vars"))
    assert updated_env["LANGFUSE_ENABLED"] == str(langfuse_available).lower()
    assert updated_env["GCP_SA_CREDENTIALS_PATH"] == "/secrets/gcp-sa-key.json"
    assert updated_env["GCP_PROJECT"] == "test-project"
    assert updated_env["GDRIVE_FOLDER_ID"] == "test-folder"
    assert updated_env["DATA_PATH"] == "data"
    assert updated_env["DB_PATH"] == "chroma_db"
    assert updated_env["REDIRECT_LOG_SHEET_ID"] == "test-sheet"
    assert updated_env["HANDOFF_ENABLED"] == "true"
    for flag in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        assert updated_env[flag] == "false"
    assert not values("--set-secrets")
    assert not values("--set-env-vars")
    secrets = dict(value.split("=", 1) for value in values("--update-secrets"))
    assert secrets["GEMINI_API_KEY"] == "ibola-gemini-api-key:latest"
    assert secrets["GCHAT_WEBHOOK_URL"] == "ibola-gchat-webhook-url:latest"
    assert secrets["/secrets/gcp-sa-key.json"] == "ibola-gcp-sa-key:latest"
    assert ("LANGFUSE_SECRET_KEY" in secrets) is langfuse_available
