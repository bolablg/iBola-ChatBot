"""Execute frontend behavior against a minimal DOM without API requests."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_answer_delivery_hides_source_metadata_and_preserves_concurrent_submit():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser-script regression checks")
    result = subprocess.run(
        [node, "tests/fixtures/recruiter_frontend.cjs"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_contextual_handoff_native_links_dismissal_and_repeat_suppression():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for browser-script regression checks")

    result = subprocess.run(
        [node, "tests/fixtures/contextual_handoff.cjs"],
        cwd=Path(__file__).resolve().parents[1],
        timeout=20,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_five_minute_inactivity_and_background_request_lifecycle():
    result = subprocess.run(
        ["node", "tests/fixtures/session_idle.cjs"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_embed_idle_closure_rejects_forged_messages_and_rotates_window():
    result = subprocess.run(
        ["node", "tests/fixtures/session_embed.cjs"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
