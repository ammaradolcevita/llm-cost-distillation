"""Tests for scripts/privacy_guard.sh, the pre-commit check that blocks secrets.

Each test makes a throwaway git repo in a temp folder, copies the guard into it,
stages one file and runs the guard. Exit code 1 = commit blocked, 0 = allowed.

Fake secrets are glued together from pieces at runtime, so this test file itself
does not contain anything the guard would block.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parent.parent / "scripts" / "privacy_guard.sh"

FAKE_ANTHROPIC = "sk-" + "ant-" + "x" * 30
FAKE_AWS_ID = "AKIA" + "ABCDEFGHIJKLMNOP"
FAKE_AWS_SECRET = "AWS_SECRET_ACCESS_KEY" + "=" + "a" * 40
FAKE_HF = "hf_" + "b" * 34


def run_guard(tmp_path: Path, filename: str, content: str) -> subprocess.CompletedProcess:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(GUARD, repo / "scripts" / "privacy_guard.sh")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    target = repo / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    subprocess.run(["git", "add", "-f", filename], cwd=repo, check=True)

    return subprocess.run(
        ["bash", "scripts/privacy_guard.sh"], cwd=repo, capture_output=True, text=True
    )


@pytest.mark.parametrize(
    "filename",
    [
        ".env",
        "adapter.safetensors",
        "models/small/weights.gguf",
        "obsidian/notes/PLAN.md",
        "private/post-draft.md",
        "PROGRESS.md",
    ],
)
def test_blocks_forbidden_files(tmp_path, filename):
    result = run_guard(tmp_path, filename, "hello\n")
    assert result.returncode == 1, result.stdout


@pytest.mark.parametrize("content", [FAKE_ANTHROPIC, FAKE_AWS_ID, FAKE_AWS_SECRET, FAKE_HF])
def test_blocks_secrets_inside_files(tmp_path, content):
    result = run_guard(tmp_path, "src/distill/config.py", f"x = '{content}'\n")
    assert result.returncode == 1, result.stdout


@pytest.mark.parametrize(
    "filename, content",
    [
        ("src/distill/run.py", "print('hello')\n"),
        (
            "data/record_test.jsonl",
            '{"message": "lunch 12,50 at Cafe De Pijp", "category": "eating_out"}\n',
        ),
        (".env.example", "ANTHROPIC_API_KEY=\n"),
        ("README.md", "# llm-cost-distillation\n"),
    ],
)
def test_allows_normal_files(tmp_path, filename, content):
    result = run_guard(tmp_path, filename, content)
    assert result.returncode == 0, result.stdout
