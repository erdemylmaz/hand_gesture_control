# Colab cell: run prepare_full.py as a background process on the VM, or report how it is doing.
#
#   colab exec -s SESSION -f training/colab/prepare_bg.py --env HG_PREP=start [--env HG_TRAIN_SHARDS=1]
#   colab exec -s SESSION -f training/colab/prepare_bg.py --env HG_PREP=poll
#   colab exec -s SESSION -f training/colab/prepare_bg.py --env HG_PREP=drive    # DRIVE=yes|no
#
# Use training/colab/prepare_bg.sh, which does both. A blocking `colab exec ... prepare_full.py --timeout 0`
# can hang for good when the client loses its connection (on 21 Dec one waited 14 h on an idle L4); the
# background process does not depend on the client, and each poll is a short exec that may fail and be retried.
# "start" does nothing if a restore is already running. "poll" prints one line: PREP_STATE=running|prepared|failed,
# then the end of the log and the disk use.
import os
import subprocess
import sys

ROOT = os.environ.get("HG_PREP_ROOT", "/content")  # tests point this at a temporary folder
DRIVE = os.environ.get("HG_PREP_DRIVE", f"{ROOT}/drive/MyDrive")
LOG = f"{ROOT}/prep.log"
PID = f"{ROOT}/prep.pid"


def running() -> bool:
    try:
        with open(PID) as handle:
            pid = int(handle.read().strip())
    except (OSError, ValueError):
        return False
    if os.path.isdir("/proc"):  # Linux (the VM): a zombie counts as ended
        try:
            with open(f"/proc/{pid}/stat") as handle:
                return handle.read().split()[2] != "Z"
        except OSError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def tail(path: str, size: int = 600) -> str:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode(errors="replace")
    except OSError:
        return ""


action = os.environ.get("HG_PREP", "poll")
if action == "drive":
    print("DRIVE=yes" if os.path.isdir(DRIVE) else "DRIVE=no")
elif action == "start":
    if running():
        print("PREP_STATE=running (already started)")
    else:
        with open(LOG, "w") as log:
            process = subprocess.Popen([sys.executable, "training/colab/prepare_full.py"], cwd=f"{ROOT}/code",
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        with open(PID, "w") as handle:
            handle.write(str(process.pid))
        print(f"PREP_STATE=running (started pid {process.pid})")
else:
    text = tail(LOG)
    state = "prepared" if "PREPARED in" in text else ("running" if running() else "failed")
    print(f"PREP_STATE={state}")
    print(text.strip())
    print(subprocess.run(["df", "-h", "/"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
