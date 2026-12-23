"""training/colab/prepare_bg.py: start the restore in the background, then report running/prepared/failed."""
import os
import subprocess
import sys
import time
from pathlib import Path

CELL = Path(__file__).resolve().parents[1] / "training" / "colab" / "prepare_bg.py"


def run_cell(root: Path, action: str) -> str:
    env = dict(os.environ, HG_PREP_ROOT=str(root), HG_PREP=action)
    return subprocess.run([sys.executable, str(CELL)], env=env, capture_output=True, text=True, check=True).stdout


def fake_restore(root: Path, body: str) -> None:
    script = root / "code" / "training" / "colab" / "prepare_full.py"
    script.parent.mkdir(parents=True)
    script.write_text(body)


def wait_state(root: Path, state: str, seconds: float = 10.0) -> str:
    deadline = time.time() + seconds
    while True:
        out = run_cell(root, "poll")
        if out.startswith(f"PREP_STATE={state}") or time.time() > deadline:
            return out
        time.sleep(0.1)


def test_prepared_after_success(tmp_path):
    fake_restore(tmp_path, "print('+ restore', flush=True)\nprint('PREPARED in 1s', flush=True)\n")
    assert run_cell(tmp_path, "start").startswith("PREP_STATE=running (started pid")
    out = wait_state(tmp_path, "prepared")
    assert out.startswith("PREP_STATE=prepared")
    assert "PREPARED in 1s" in out


def test_failed_when_the_restore_dies(tmp_path):
    fake_restore(tmp_path, "raise SystemExit('shard sha256 mismatch')\n")
    run_cell(tmp_path, "start")
    out = wait_state(tmp_path, "failed")
    assert out.startswith("PREP_STATE=failed")
    assert "sha256 mismatch" in out


def test_running_and_no_second_start(tmp_path):
    fake_restore(tmp_path, "import time\ntime.sleep(30)\n")
    first = run_cell(tmp_path, "start")
    try:
        assert run_cell(tmp_path, "poll").startswith("PREP_STATE=running")
        assert run_cell(tmp_path, "start").startswith("PREP_STATE=running (already started)")
    finally:
        pid = int((tmp_path / "prep.pid").read_text())
        os.kill(pid, 9)
    assert "started pid" in first


def test_drive_check(tmp_path):
    assert run_cell(tmp_path, "drive").strip() == "DRIVE=no"
    (tmp_path / "drive" / "MyDrive").mkdir(parents=True)
    assert run_cell(tmp_path, "drive").strip() == "DRIVE=yes"
