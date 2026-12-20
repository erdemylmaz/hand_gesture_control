#!/usr/bin/env python3
"""Mac-side watcher for the Colab pilot sessions. Standard library only; drives the `colab` CLI.

    caffeinate -is python3 training/colab/watch.py --sessions hgc --floor 186.2

Every `--interval` seconds it reads the compute-unit balance and each session's
/content/hg/status.json, and prints ONE line per event:
  `<time> <session> <kind> <text>` for runner events (launch, start, epoch milestone, finished,
  skip, deadline, error, done), `pulled` for each file copied to the Mac, `stopped` when it stops
  a session, `relaunch` when it re-attaches a keep-alive cell to an idle kernel, and `balance`
  lines (first poll, then every drop of `--balance-step` units).
Only small files cross the network to the Mac (the Mac may be on a mobile hotspot): status.json
and each finished run's result JSON (to training/results/pilots/<name>.json). ONNX exports stay on
Drive and are listed with their size; `--pull-onnx` also copies them to models/weights/<name>.onnx.
A session whose runner is done is stopped once its result files are pulled and its exports are on
Drive. Polls are at most every 5 minutes. `--sessions` takes several sessions (e.g. the two full training
runs); each is stopped on its own when its runner is done, and --floor is one floor for all of them: when
the balance is at or below it, every session still watched gets a final pull and is stopped, and the
watcher exits. It also exits when no watched session is left.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# On the always-on server `colab` and the `caffeinate` shim live in ~/bin, which a non-login shell
# (ssh host command, nohup from a script) does not have on PATH.
_HOME_BIN = os.path.expanduser("~/bin")
if os.path.isdir(_HOME_BIN) and _HOME_BIN not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _HOME_BIN + os.pathsep + os.environ.get("PATH", "")
RESULTS = os.path.join(REPO, "training", "results", "pilots")
WEIGHTS = os.path.join(REPO, "models", "weights")
LOGS = os.path.join(REPO, "training", "colab", "logs")


def say(session: str, kind: str, text: str) -> None:
    print(f"{dt.datetime.now():%m-%d %H:%M} {session:6} {kind:9} {text}", flush=True)


def colab(*args: str, timeout: int = 180) -> tuple[int, str]:
    try:
        done = subprocess.run(["colab", *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    text = "\n".join(line for line in (done.stdout + done.stderr).splitlines() if not line.startswith("[colab]"))
    return done.returncode, text


def balance() -> float | None:
    code, text = colab("usage")
    match = re.search(r"Current balance:\s*([0-9.]+)", text)
    return float(match.group(1)) if code == 0 and match else None


def live_sessions() -> set[str] | None:
    code, text = colab("sessions")
    if code != 0:
        return None
    return set(re.findall(r"^\[([^\]]+)\]", text, flags=re.M))


def download(session: str, remote: str, local: str) -> bool:
    os.makedirs(os.path.dirname(local), exist_ok=True)
    temporary = local + ".part"
    code, _ = colab("download", "-s", session, remote, temporary, timeout=900)
    if code != 0 or not os.path.exists(temporary) or os.path.getsize(temporary) == 0:
        if os.path.exists(temporary):
            os.remove(temporary)
        return False
    os.replace(temporary, local)
    return True


def read_status(session: str) -> dict | None:
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "status.json")
        if not download(session, "/content/hg/status.json", path):
            return None
        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError:
            return None


class Watcher:
    def __init__(self, args):
        self.args = args
        self.sessions = [s for s in args.sessions.split(",") if s]
        self.active = set(self.sessions)
        self.seq = {s: 0 for s in self.sessions}
        self.pulled: set[tuple[str, str]] = set()
        self.unreachable = {s: 0 for s in self.sessions}
        self.relaunches = {s: 0 for s in self.sessions}
        self.last_balance: float | None = None
        self.statuses: dict[str, dict] = {}
        self.done_seen: dict[str, bool] = {}

    def pull_finished(self, session: str, status: dict) -> bool:
        """Pull every finished run's files; True when everything listed is on the Mac."""
        complete = True
        for name, entry in (status.get("finished") or {}).items():
            wanted = []
            if entry.get("result"):
                wanted.append((entry["result"], os.path.join(RESULTS, f"{name}.json")))
            if entry.get("status") == "error":
                remote_error = entry.get("error_file") or f"{status.get('persist')}/results/{name}.error.json"
                wanted.append((remote_error, os.path.join(RESULTS, f"{name}.error.json")))
            if entry.get("onnx") and self.args.pull_onnx:
                wanted.append((entry["onnx"], os.path.join(WEIGHTS, f"{name}.onnx")))
            for remote, local in wanted:
                if (session, remote) in self.pulled:
                    continue
                if download(session, remote, local):
                    self.pulled.add((session, remote))
                    say(session, "pulled", f"{os.path.relpath(local, REPO)} ({os.path.getsize(local) / 1e3:.0f} kB)")
                    if local.endswith(".json") and not self.args.pull_onnx and entry.get("onnx"):
                        try:
                            with open(local) as handle:
                                size = json.load(handle).get("onnx", {}).get("bytes")
                            say(session, "onnx", f"{entry['onnx']} ({size / 1e6:.1f} MB) kept on the VM/Drive")
                        except (ValueError, TypeError, AttributeError):
                            pass
                else:
                    complete = False
                    say(session, "error", f"could not pull {remote}")
        return complete

    def poll_session(self, session: str, live: set[str] | None) -> None:
        status = read_status(session)
        if status is None:
            self.unreachable[session] += 1
            if live is not None and session not in live:
                say(session, "gone", "session no longer exists on Colab; results so far are on Drive if it was mounted")
                self.active.discard(session)
            elif self.unreachable[session] in (1, 3, 10):
                say(session, "error", f"status.json unreachable ({self.unreachable[session]} polls)")
            return
        self.unreachable[session] = 0
        self.statuses[session] = status
        for event in status.get("events", []):
            if event["seq"] > self.seq[session]:
                say(session, event["kind"], event["text"])
                self.seq[session] = event["seq"]
        complete = self.pull_finished(session, status)
        exports_safe = self.args.pull_onnx or str(status.get("persist", "")).startswith("/content/drive/")
        if status.get("state") == "done" and complete and exports_safe:
            # Stop one poll later, so Drive has time to upload the last export before the VM goes away.
            if self.done_seen.get(session):
                self.finish(session, "runner done, results pulled, exports on Drive")
                return
            self.done_seen[session] = True
            say(session, "done", "runner done and results pulled; stopping the session at the next poll")
            return
        if status.get("state") == "done" and not exports_safe:
            say(session, "attention", "runner done but its exports are only on the VM disk; not stopping (use --pull-onnx)")
        if status.get("state") != "done" and self.args.relaunch and self.relaunches[session] < self.args.max_relaunches:
            code, text = colab("status", "-s", session)
            if code == 0 and "Status: IDLE" in text:
                self.relaunches[session] += 1
                os.makedirs(LOGS, exist_ok=True)
                log = open(os.path.join(LOGS, f"{session}.relaunch{self.relaunches[session]}.log"), "w")
                subprocess.Popen(
                    ["caffeinate", "-is", "colab", "exec", "-s", session, "-f",
                     os.path.join(REPO, "training", "colab", "run_cell.py"), "--timeout", "0"],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                say(session, "relaunch", f"kernel idle while the runner is not done: keep-alive cell re-attached ({self.relaunches[session]}/{self.args.max_relaunches})")

    def finish(self, session: str, reason: str) -> None:
        with tempfile.NamedTemporaryFile("w", suffix=".ok", delete=False) as handle:
            handle.write(dt.datetime.now(dt.timezone.utc).isoformat())
        colab("upload", "-s", session, handle.name, "/content/hg/pulled.ok")
        os.remove(handle.name)
        code, text = colab("stop", "-s", session)
        say(session, "stopped", f"{reason} (colab stop exit {code})")
        self.active.discard(session)

    def run(self) -> None:
        say("-", "watch", f"sessions {','.join(self.sessions)}, floor {self.args.floor}, every {self.args.interval}s")
        while self.active:
            units = balance()
            if units is not None and (self.last_balance is None or self.last_balance - units >= self.args.balance_step):
                say("-", "balance", f"{units:.2f} units (floor {self.args.floor}, active {','.join(sorted(self.active))})")
                self.last_balance = units
            live = live_sessions()
            for session in sorted(self.active):
                self.poll_session(session, live)
            if units is not None and units <= self.args.floor:
                say("-", "floor", f"balance {units:.2f} <= floor {self.args.floor}: final pull and stop")
                for session in sorted(self.active):
                    status = read_status(session) or self.statuses.get(session) or {}
                    self.pull_finished(session, status)
                    self.finish(session, "balance floor reached")
                break
            if self.args.once:
                return
            if self.active:
                time.sleep(self.args.interval)
        say("-", "exit", "no active sessions left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", default="hgc")
    parser.add_argument("--floor", type=float, required=True)
    parser.add_argument("--interval", type=int, default=300, help="seconds between polls (minimum 300)")
    parser.add_argument("--pull-onnx", action="store_true", help="also copy ONNX exports to models/weights (not on a hotspot)")
    parser.add_argument("--balance-step", type=float, default=1.0)
    parser.add_argument("--no-relaunch", dest="relaunch", action="store_false")
    parser.add_argument("--max-relaunches", type=int, default=3, help="keep-alive re-attaches per session; a flaky network needs more")
    parser.add_argument("--once", action="store_true", help="poll once and exit (a check, not the long haul)")
    args = parser.parse_args()
    args.interval = max(300, args.interval)
    Watcher(args).run()


if __name__ == "__main__":
    sys.exit(main())
