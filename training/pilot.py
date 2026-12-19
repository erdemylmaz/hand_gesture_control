"""Pilot runner: train every candidate with the same budget, evaluate, export ONNX. Runs on Colab.

`python -m training.pilot run --config training/pilot_config.json --session hgc --deadline ISO
 --hard-deadline ISO [--persist DIR]` trains, in priority order, the runs the config assigns to the
session. Every run gets the same `train` arguments (image size, epochs, batch, seed, augmentation);
only the architecture (the starting weights) differs. For each run it:

1. skips it when `<persist>/results/<name>.json` says `finished`;
2. skips it when the time estimate does not fit before `--deadline` (recorded as `skipped_deadline`);
3. trains into `/content/hg/runs/<name>` and copies `last.pt`, `best.pt` and `results.csv` to
   `<persist>/runs/<name>` after every epoch; a run with a checkpoint resumes (from local disk, or
   from the persist copy on a fresh VM); past `--hard-deadline` it stops after the current epoch;
4. validates `best.pt` on the val and the test split, exports a dynamic ONNX to
   `<persist>/export/<name>.onnx` (checked at 320, 416 and 512), and writes the result JSON.

Progress goes to `/content/hg/status.json` (and `<persist>/status/<session>.json`): the current run
and epoch, the finished runs with their result and ONNX paths, and an event list the Mac watcher
prints. `python -m training.pilot smoke-data` builds tiny datasets for the smoke tests.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import socket
import sys
import time
import traceback

CANDIDATES = {
    "joints-yolo26n": {"task": "joints", "weights": "yolo26n-pose.pt"},
    "gestures-yolo26n": {"task": "gestures", "weights": "yolo26n.pt"},
    "joints-yolo11n": {"task": "joints", "weights": "yolo11n-pose.pt"},
    "joints-yolo26s": {"task": "joints", "weights": "yolo26s-pose.pt"},
    "gestures-yolo11n": {"task": "gestures", "weights": "yolo11n.pt"},
    "gestures-yolov10n": {"task": "gestures", "weights": "yolov10n.pt"},
    "gestures-yolo26s": {"task": "gestures", "weights": "yolo26s.pt"},
    "hands-yolov10n": {"task": "hands", "weights": "yolov10n.pt"},
}
PRIORITY = tuple(CANDIDATES)
LOCAL = os.environ.get("HG_LOCAL", "/content/hg")  # override only for isolated tests on a busy VM
STATUS_LOCAL = f"{LOCAL}/status.json"
DRIVE = "/content/drive/MyDrive/hand-gesture"


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def default_persist() -> str:
    return DRIVE if os.path.isdir("/content/drive/MyDrive") else f"{LOCAL}/persist"


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp{os.getpid()}"
    with open(temporary, "w") as handle:
        json.dump(data, handle, indent=1, default=str)
    os.replace(temporary, path)


def read_json(path: str):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def results_rows(csv_path: str) -> list[dict]:
    """results.csv of an Ultralytics run as a list of dicts with float values (column names stripped)."""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path) as handle:
        rows = []
        for row in csv.DictReader(handle):
            parsed = {}
            for key, value in row.items():
                try:
                    parsed[key.strip()] = float(value)
                except (TypeError, ValueError):
                    parsed[key.strip()] = value
            rows.append(parsed)
    return rows


def plan_minutes(config: dict, name: str, epochs_done: int = 0) -> float:
    """Estimated wall minutes for the rest of one run: remaining epochs x minutes per epoch, plus
    evaluation and export."""
    per_epoch = config.get("minutes_per_epoch", {}).get(name, config.get("default_minutes_per_epoch", 10))
    remaining = max(0, int(config["train"]["epochs"]) - epochs_done)
    return remaining * per_epoch + config.get("overhead_minutes", 8)


def run_matches(local_dir: str, data_yaml: str, epochs: int) -> bool:
    """True when the run folder was made for this dataset and epoch count (smoke leftovers are not)."""
    import yaml

    try:
        with open(f"{local_dir}/args.yaml") as handle:
            saved = yaml.safe_load(handle) or {}
    except OSError:
        return False
    return saved.get("data") == data_yaml and int(saved.get("epochs", -1)) == epochs


class Status:
    """The status file the watcher reads: state, current run/epoch, finished runs, events."""

    def __init__(self, session: str, persist: str, runs: list[str]):
        previous = read_json(STATUS_LOCAL) or {}
        same = previous.get("session") == session
        self.data = {
            "session": session,
            "host": socket.gethostname(),
            "persist": persist,
            "runs": runs,
            "state": "starting",
            "current": None,
            "finished": previous.get("finished", {}) if same else {},
            "events": previous.get("events", []) if same else [],
            "seq": previous.get("seq", 0) if same else 0,
            "updated": iso(now()),
        }
        self.persist = persist
        self.save()

    def event(self, kind: str, text: str) -> None:
        self.data["seq"] += 1
        self.data["events"] = (self.data["events"] + [{"seq": self.data["seq"], "time": iso(now()), "kind": kind, "text": text}])[-200:]
        print(f"[{kind}] {text}", flush=True)
        self.save()

    def save(self) -> None:
        self.data["updated"] = iso(now())
        write_json(STATUS_LOCAL, self.data)
        try:
            write_json(f"{self.persist}/status/{self.data['session']}.json", self.data)
        except OSError as error:  # Drive hiccup: the local copy is enough for the watcher
            print(f"status copy to persist failed: {error}", flush=True)


def copy_checkpoints(local_dir: str, persist_dir: str) -> None:
    os.makedirs(f"{persist_dir}/weights", exist_ok=True)
    for relative in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml"):
        source = f"{local_dir}/{relative}"
        if os.path.exists(source):
            temporary = f"{persist_dir}/{relative}.tmp"
            shutil.copyfile(source, temporary)
            os.replace(temporary, f"{persist_dir}/{relative}")


def restore_checkpoints(local_dir: str, persist_dir: str) -> bool:
    """Copy a persisted run back to local disk (fresh VM). True when a last.pt is now local."""
    if os.path.exists(f"{local_dir}/weights/last.pt"):
        return True
    if not os.path.exists(f"{persist_dir}/weights/last.pt"):
        return False
    os.makedirs(f"{local_dir}/weights", exist_ok=True)
    for relative in ("weights/last.pt", "weights/best.pt", "results.csv", "args.yaml"):
        if os.path.exists(f"{persist_dir}/{relative}"):
            shutil.copyfile(f"{persist_dir}/{relative}", f"{local_dir}/{relative}")
    return True


def metrics_of(result, task: str, names: dict) -> dict:
    out = {"results": {k: float(v) for k, v in result.results_dict.items()}, "speed_ms": dict(result.speed)}
    box = result.box
    try:
        out["per_class_box"] = {
            names[int(c)]: {"ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i]), "p": float(box.p[i]), "r": float(box.r[i])}
            for i, c in enumerate(box.ap_class_index)
        }
    except Exception as error:  # metrics layout differs between versions: keep the summary
        out["per_class_box_error"] = str(error)
    if task == "joints":
        out["pose"] = {"map50": float(result.pose.map50), "map50_95": float(result.pose.map)}
    return out


def train_one(name: str, config: dict, args, status: Status) -> dict:
    import torch
    import ultralytics
    from ultralytics import YOLO

    from training.export import describe_onnx, export_onnx

    candidate = CANDIDATES[name]
    task = candidate["task"]
    data_yaml = f"{config['data_root']}/{task}.yaml"
    local_dir = f"{LOCAL}/runs/{name}"
    persist_dir = f"{args.persist}/runs/{name}"
    result_path = f"{args.persist}/results/{name}.json"
    onnx_path = f"{args.persist}/export/{name}.onnx"
    train_args = dict(config["train"])
    epochs = int(train_args["epochs"])
    hard_deadline = parse_iso(args.hard_deadline)
    record = {
        "name": name,
        "task": task,
        "weights": candidate["weights"],
        "session": args.session,
        "data": data_yaml,
        "train_args": train_args,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "started": iso(now()),
        "status": "running",
    }
    interrupted = {"value": False}
    epoch_start = {"time": time.time(), "last": 0}

    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch + 1
        if epoch <= epoch_start["last"]:
            return  # final_eval calls this hook again after stripping the checkpoints: keep the copies
        epoch_start["last"] = epoch
        seconds = time.time() - epoch_start["time"]
        epoch_start["time"] = time.time()
        metrics = {k: round(float(v), 5) for k, v in (trainer.metrics or {}).items()}
        try:
            copy_checkpoints(local_dir, persist_dir)
        except OSError as error:
            status.event("error", f"{name}: checkpoint copy to persist failed: {error}")
        status.data["current"] = {"run": name, "epoch": epoch, "epochs": epochs, "epoch_seconds": round(seconds, 1), "metrics": metrics}
        every = int(config.get("event_every_epochs", 5))
        if epoch == 1 or epoch % every == 0 or epoch == epochs:
            key = "metrics/mAP50-95(P)" if task == "joints" else "metrics/mAP50-95(B)"
            status.event("epoch", f"{name} epoch {epoch}/{epochs} ({seconds / 60:.1f} min) {key}={metrics.get(key)}")
        else:
            status.save()
        if now() > hard_deadline and epoch < epochs:
            interrupted["value"] = True
            trainer.stop = True
            status.event("deadline", f"{name}: hard deadline passed, stopping after epoch {epoch}/{epochs}")

    os.makedirs(f"{LOCAL}/pretrained", exist_ok=True)
    os.chdir(f"{LOCAL}/pretrained")  # pretrained weights download here
    phase = (read_json(f"{persist_dir}/phase.json") or {}).get("phase", "train")
    rows = results_rows(f"{local_dir}/results.csv") or results_rows(f"{persist_dir}/results.csv")
    if phase == "train" and len(rows) >= epochs and restore_checkpoints(local_dir, persist_dir):
        phase = "trained"  # training finished before an evaluation or export crash
    started = time.time()
    if phase == "train":
        restored = restore_checkpoints(local_dir, persist_dir)
        if restored and not run_matches(local_dir, data_yaml, epochs):
            status.event("reset", f"{name}: existing checkpoint is for another dataset or epoch count; starting fresh")
            shutil.rmtree(local_dir, ignore_errors=True)
            shutil.rmtree(persist_dir, ignore_errors=True)
            restored = False
        if restored:
            status.event("resume", f"{name}: resuming from {local_dir}/weights/last.pt ({len(rows)} epochs done)")
            model = YOLO(f"{local_dir}/weights/last.pt")
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            model.train(resume=True)
        else:
            shutil.rmtree(local_dir, ignore_errors=True)
            status.event("start", f"{name}: training {candidate['weights']} on {task}, {epochs} epochs")
            model = YOLO(candidate["weights"])
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            model.train(data=data_yaml, project=f"{LOCAL}/runs", name=name, exist_ok=True, **train_args)
        if not interrupted["value"]:
            copy_checkpoints(local_dir, persist_dir)  # the stripped final weights
            write_json(f"{persist_dir}/phase.json", {"phase": "trained"})
        # An interrupted run keeps the persisted last.pt of its last epoch (resumable) and is still
        # evaluated and exported from best.pt, with status "interrupted".
    record["train_seconds_this_process"] = round(time.time() - started, 1)
    rows = results_rows(f"{local_dir}/results.csv")
    record["per_epoch"] = rows
    record["epochs_done"] = len(rows)
    record["train_seconds_total"] = rows[-1].get("time") if rows else None  # Ultralytics' cumulative time

    best = f"{local_dir}/weights/best.pt"
    model = YOLO(best)
    names = model.names
    record["names"] = names
    record["resolved_train_args"] = (getattr(model, "ckpt", None) or {}).get("train_args")  # optimizer=auto resolved
    for split in ("val", "test"):
        result = model.val(
            data=data_yaml, split=split, imgsz=train_args["imgsz"], batch=train_args.get("batch", 32),
            plots=False, project=f"{LOCAL}/val", name=f"{name}-{split}", exist_ok=True, verbose=False,
        )
        record[split] = metrics_of(result, task, names)
    record["export_args"] = export_onnx(best, onnx_path, int(train_args["imgsz"]))
    record["onnx"] = describe_onnx(onnx_path, tuple(config.get("export_check_sizes", (320, 416, 512))))
    record.update(status="interrupted" if interrupted["value"] else "finished", finished=iso(now()))
    write_json(result_path, record)
    if not interrupted["value"]:
        write_json(f"{persist_dir}/phase.json", {"phase": "done"})
    return record


def cmd_run(args) -> None:
    sys.path.insert(0, "/content/code")
    with open(args.config) as handle:
        config = json.load(handle)
    if args.data_root:
        config["data_root"] = args.data_root
    if args.epochs:
        config["train"]["epochs"] = args.epochs
    runs = args.runs.split(",") if args.runs else config["sessions"][args.session]
    deadline = parse_iso(args.deadline)
    os.makedirs(f"{args.persist}/results", exist_ok=True)
    os.makedirs(f"{args.persist}/export", exist_ok=True)
    write_json(f"{args.persist}/config_used/{args.session}.json", {"config": config, "runs": runs, "args": vars(args)})
    status = Status(args.session, args.persist, runs)
    status.data["state"] = "running"
    status.event("launch", f"session {args.session}: runs {runs}, deadline {args.deadline}, hard {args.hard_deadline}")
    ratios: list[float] = []  # measured / estimated minutes per epoch of the runs finished so far
    for name in runs:
        result_path = f"{args.persist}/results/{name}.json"
        previous = read_json(result_path) or {}
        if previous.get("status") == "finished":
            status.data["finished"][name] = {"status": "finished", "result": result_path, "onnx": f"{args.persist}/export/{name}.onnx"}
            status.save()
            continue
        done_rows = results_rows(f"{args.persist}/runs/{name}/results.csv")
        scale = min(2.0, max(0.8, sum(ratios) / len(ratios))) if ratios else 1.0
        estimate = plan_minutes(config, name, len(done_rows)) * scale
        if now() + dt.timedelta(minutes=estimate) > deadline:
            status.data["finished"][name] = {"status": "skipped_deadline", "estimate_minutes": estimate}
            status.event("skip", f"{name}: estimated {estimate:.0f} min (x{scale:.2f} calibration) does not fit before the deadline {args.deadline}")
            continue
        try:
            record = train_one(name, config, args, status)
        except Exception as error:
            trace = traceback.format_exc()
            write_json(f"{args.persist}/results/{name}.error.json", {"name": name, "error": str(error), "trace": trace, "time": iso(now())})
            status.data["finished"][name] = {"status": "error", "error": f"{type(error).__name__}: {error}"[:300]}
            status.event("error", f"{name}: {type(error).__name__}: {str(error)[:200]}")
            continue
        per_epoch = config.get("minutes_per_epoch", {}).get(name)
        if record.get("train_seconds_total") and record.get("epochs_done") and per_epoch:
            measured = record["train_seconds_total"] / 60 / record["epochs_done"]
            ratios.append(measured / per_epoch)
            record["minutes_per_epoch_measured"] = round(measured, 2)
        entry = {"status": record["status"], "result": result_path, "onnx": f"{args.persist}/export/{name}.onnx"}
        test = record["test"]["results"]
        key = "metrics/mAP50-95(P)" if record["task"] == "joints" else "metrics/mAP50-95(B)"
        status.data["finished"][name] = entry
        status.event(
            record["status"],
            f"{name}: {record['epochs_done']}/{record['train_args']['epochs']} epochs, test {key}={test.get(key, float('nan')):.4f}, "
            f"onnx {record['onnx']['bytes'] / 1e6:.1f} MB",
        )
        status.data["current"] = None
        status.save()
        if now() > parse_iso(args.hard_deadline):
            break
    status.data["state"] = "done"
    status.event("done", f"session {args.session}: " + ", ".join(f"{k}={v['status']}" for k, v in status.data["finished"].items()))


def cmd_probe(args) -> None:
    """Steady-state training speed and one validation pass per architecture, on the real data.
    Trains one epoch on `--fraction` of the train split; writes probe.json (minutes per full epoch)."""
    import math

    from ultralytics import YOLO

    from training.export import export_onnx

    with open(args.config) as handle:
        config = json.load(handle)
    out = read_json(f"{LOCAL}/probe.json") or {}
    os.makedirs(f"{LOCAL}/pretrained", exist_ok=True)
    os.chdir(f"{LOCAL}/pretrained")
    overrides = {k: json.loads(v) for k, v in (item.split("=", 1) for item in args.set)}
    for name in args.runs.split(","):
        key = name + (f"+{args.tag}" if args.tag else "")
        if key in out:
            continue
        candidate = CANDIDATES[name]
        train_args = dict(config["train"], epochs=1, fraction=args.fraction, **overrides)
        batch_times: list[float] = []
        marks: dict = {}
        model = YOLO(candidate["weights"])
        model.add_callback("on_train_batch_end", lambda trainer: batch_times.append(time.time()))
        model.add_callback("on_train_epoch_end", lambda trainer: marks.setdefault("train_end", time.time()))
        model.add_callback("on_fit_epoch_end", lambda trainer: marks.setdefault("val_end", time.time()))
        start = time.time()
        model.train(data=f"{config['data_root']}/{candidate['task']}.yaml", project=f"{LOCAL}/probe", name=name, exist_ok=True, **train_args)
        steady = batch_times[args.skip :]
        per_batch = (steady[-1] - steady[0]) / max(1, len(steady) - 1)
        batches = math.ceil(args.train_images / int(train_args["batch"]))
        val_seconds = marks["val_end"] - marks["train_end"]
        entry = {
            "seconds_per_batch": round(per_batch, 4),
            "images_per_second": round(int(train_args["batch"]) / per_batch, 1),
            "val_seconds": round(val_seconds, 1),
            "probe_wall_seconds": round(time.time() - start, 1),
            "minutes_per_epoch": round((batches * per_batch + val_seconds) / 60, 2),
            "batches_measured": len(steady),
        }
        if args.export:
            path = f"{LOCAL}/probe/{name}.onnx"
            export_onnx(f"{LOCAL}/probe/{name}/weights/last.pt", path, int(train_args["imgsz"]))
            entry["onnx_bytes"] = os.path.getsize(path)
        entry["overrides"] = overrides
        out[key] = entry
        write_json(f"{LOCAL}/probe.json", out)
        print("PROBE", key, entry, flush=True)


def cmd_smoke_data(args) -> None:
    """Tiny copies of the three datasets (hardlinks) for one-epoch smoke tests."""
    import glob

    for task in ("joints", "gestures", "hands"):
        for split, count in (("train", args.train), ("val", args.val), ("test", args.val)):
            images = sorted(glob.glob(f"{args.data_root}/{task}/images/{split}/*.jpg"))[:count]
            for sub in ("images", "labels"):
                os.makedirs(f"{args.out}/{task}/{sub}/{split}", exist_ok=True)
            for image in images:
                stem = os.path.basename(image)[:-4]
                for source, sub, ext in ((image, "images", ".jpg"), (image.replace("/images/", "/labels/")[:-4] + ".txt", "labels", ".txt")):
                    target = f"{args.out}/{task}/{sub}/{split}/{stem}{ext}"
                    if not os.path.exists(target):
                        os.link(source, target)
        with open(f"{args.data_root}/{task}.yaml") as handle:
            text = handle.read().replace(f"path: {args.data_root}/", f"path: {args.out}/")
        with open(f"{args.out}/{task}.yaml", "w") as handle:
            handle.write(text)
    print("smoke data in", args.out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.pilot")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", default="/content/code/training/pilot_config.json")
    run.add_argument("--session", required=True)
    run.add_argument("--deadline", required=True, help="UTC ISO time; no run starts that would end after it")
    run.add_argument("--hard-deadline", required=True, help="UTC ISO time; a running run stops after its epoch")
    run.add_argument("--persist", default=None)
    run.add_argument("--runs", default=None, help="comma list overriding the config's session runs")
    run.add_argument("--data-root", default=None)
    run.add_argument("--epochs", type=int, default=None)
    probe = sub.add_parser("probe")
    probe.add_argument("--config", default="/content/code/training/pilot_config.json")
    probe.add_argument("--runs", required=True)
    probe.add_argument("--fraction", type=float, default=0.05)
    probe.add_argument("--skip", type=int, default=15, help="warm-up batches left out of the timing")
    probe.add_argument("--train-images", type=int, default=48000)
    probe.add_argument("--export", action="store_true")
    probe.add_argument("--set", action="append", default=[], help="train arg override, key=json_value")
    probe.add_argument("--tag", default="", help="suffix for the probe.json key of an override probe")
    smoke = sub.add_parser("smoke-data")
    smoke.add_argument("--data-root", default=f"{LOCAL}/data")
    smoke.add_argument("--out", default=f"{LOCAL}/smoke")
    smoke.add_argument("--train", type=int, default=300)
    smoke.add_argument("--val", type=int, default=60)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        args.persist = args.persist or default_persist()
        cmd_run(args)
    elif args.cmd == "probe":
        cmd_probe(args)
    else:
        cmd_smoke_data(args)


if __name__ == "__main__":
    main()
