# Colab kernel cell: start (or re-attach to) the pilot runner and keep the kernel busy while it works.
#
# A busy kernel keeps the Colab VM assigned; the runner itself is a separate process group, so it
# survives this cell being interrupted. Parameters come from --env (first launch) and are saved to
# /content/hg/launch.json, so a re-launch with no --env re-attaches with the same deadlines:
#   colab exec -s hgc2 -f training/colab/run_cell.py --timeout 0 \
#     --env HG_SESSION=hgc2 --env HG_DEADLINE=2026-12-19T19:00:00Z --env HG_HARD_DEADLINE=2026-12-19T19:30:00Z
# Optional: HG_RUNS (comma list), HG_STOP_GRACE_MIN (default 10).
# When the runner is done it waits for the watcher's ack (/content/hg/pulled.ok) or the grace period,
# then unassigns this VM so an idle session does not keep billing; if results and exports are only on
# the VM disk (Drive not mounted) it unassigns only after the ack.
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time

LAUNCH = "/content/hg/launch.json"
PID = "/content/hg/pilot.pid"
LOG = "/content/hg/pilot.log"
STATUS = "/content/hg/status.json"
ACK = "/content/hg/pulled.ok"

keys = ("HG_SESSION", "HG_DEADLINE", "HG_HARD_DEADLINE", "HG_RUNS", "HG_STOP_GRACE_MIN")
params = {k: os.environ[k] for k in keys if os.environ.get(k)}
if params.get("HG_SESSION"):
    os.makedirs("/content/hg", exist_ok=True)
    with open(LAUNCH, "w") as handle:
        json.dump(params, handle)
else:
    with open(LAUNCH) as handle:
        params = json.load(handle)


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def parse(text):
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().split()[2] != "Z"
    except OSError:
        return False


def read_status():
    try:
        with open(STATUS) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def start_runner():
    command = [sys.executable, "-m", "training.pilot", "run", "--session", params["HG_SESSION"],
               "--deadline", params["HG_DEADLINE"], "--hard-deadline", params["HG_HARD_DEADLINE"]]
    if params.get("HG_RUNS"):
        command += ["--runs", params["HG_RUNS"]]
    process = subprocess.Popen(command, cwd="/content/code", stdout=open(LOG, "a"), stderr=subprocess.STDOUT,
                               start_new_session=True)
    with open(PID, "w") as handle:
        handle.write(str(process.pid))
    print(f"started pilot runner pid {process.pid}: {' '.join(command)}", flush=True)
    return process.pid


def finished_here():
    status = read_status()
    return status.get("state") == "done" and status.get("session") == params["HG_SESSION"]


pid = None
if os.path.exists(PID):
    with open(PID) as handle:
        pid = int(handle.read().strip() or 0)
if pid and alive(pid):
    print(f"re-attached to pilot runner pid {pid}", flush=True)
elif finished_here():
    print("runner already finished on this VM", flush=True)
    pid = None
else:
    pid = start_runner()

hard = parse(params["HG_HARD_DEADLINE"])
last_beat = 0.0
restarts = 0
while pid:
    while alive(pid):
        time.sleep(30)
        if time.time() - last_beat > 600:
            last_beat = time.time()
            current = read_status().get("current") or {}
            print(f"{utc_now():%H:%M:%SZ} heartbeat: {current.get('run')} epoch {current.get('epoch')}/{current.get('epochs')}", flush=True)
        if utc_now() > hard + dt.timedelta(minutes=20):
            print("hard deadline + 20 min passed: terminating the runner", flush=True)
            os.killpg(pid, signal.SIGTERM)
            time.sleep(60)
            if alive(pid):
                os.killpg(pid, signal.SIGKILL)
            break
    # The runner exited. A crash (state not done) restarts it, at most twice, before the hard deadline.
    if finished_here() or restarts >= 2 or utc_now() > hard:
        break
    restarts += 1
    print(f"runner exited without finishing; restart {restarts}/2", flush=True)
    pid = start_runner()

status = read_status()
print("runner finished:", json.dumps(status.get("finished", {}))[:2000], flush=True)
grace = float(params.get("HG_STOP_GRACE_MIN", 10))
on_drive = str(status.get("persist", "")).startswith("/content/drive/")
waited = 0.0
while not os.path.exists(ACK) and (waited < grace * 60 or not on_drive):
    time.sleep(30)
    waited += 30
print(f"ack present: {os.path.exists(ACK)}, persist on Drive: {on_drive}; unassigning this VM", flush=True)
try:
    if on_drive:
        from google.colab import drive

        drive.flush_and_unmount()  # finish pending Drive uploads before the VM goes away
except Exception as error:
    print(f"drive flush failed: {error}", flush=True)
try:
    from google.colab import runtime

    runtime.unassign()
except Exception as error:  # the watcher's `colab stop` is the other path
    print(f"unassign failed: {error}", flush=True)
