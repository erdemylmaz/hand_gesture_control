"""Full training of joints-yolo26n on full-v1 (Colab GPU), reusing the pilot runner's pieces.

    python -m training.full_train plan  --probe probe.json --units-per-hour U [--batch B]   (anywhere)
    python -m training.full_train probe [--batches 32,64,128] [--units-per-hour U]          (GPU VM)
    python -m training.full_train run --session S --deadline ISO --hard-deadline ISO
        [--epochs N | --units-per-hour U [--minutes-per-epoch M]] [--batch B] [--set-epochs N] [--fresh]

`run` (normally started by the keep-alive cell `training/colab/run_cell.py`, see training/README.md):
1. waits for Drive (no local fallback: checkpoints must survive the VM) and needs `training.full
   restore` to have put the complete full-v1 on this VM;
2. decides with `resume_decision`: start (warm start from the pilot's best.pt on Drive, else
   yolo26n-pose.pt), resume from Drive `runs/<name>/weights/last.pt` with the epoch count frozen in
   `runs/<name>/plan.json`, evaluate a finished training, or nothing (result already final). It never
   deletes a run: `--fresh` renames the Drive run folder aside;
3. trains with the config's `train` arguments (epochs from `plan_epochs`, cosine LR, warmup 1 epoch,
   close_mosaic from `close_mosaic_for`, workers = CPU count) and copies last.pt, best.pt,
   results.csv to Drive after every epoch, plus the Ultralytics label caches once;
4. stops after an epoch when the next one would end after `--deadline` (or after the hard deadline
   minus the evaluation time), or when `<persist>/runs/<name>/STOP` exists (a pause: no evaluation);
5. evaluates best.pt on the val and test splits (the pilots' 6k + 6k), exports ONNX to
   `<persist>/export/<name>.onnx` checked at 320/416/512, and writes `<persist>/results/<name>.json`
   (with the plan, its formula and numbers) and a local copy the watcher pulls.
Progress: `/content/hg/status.json` and `<persist>/status/<session>.json` (`pilot.Status`, the format
`training/colab/watch.py` reads).

Pure helpers (unit-tested on the Mac): `epoch_minutes`, `plan_epochs`, `close_mosaic_for`,
`resume_decision`, `stop_reason`, `probe_entry_for`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import socket
import sys
import time
import traceback
from collections.abc import Mapping

from training import full
from training.pilot import (
    LOCAL, Status, copy_checkpoints, iso, metrics_of, now, parse_iso, read_json, restore_checkpoints, results_rows,
    write_json,
)

CONFIG = "/content/code/training/full_config.json"
DRIVE = full.DRIVE
DEFAULT_BUDGET = {
    "train_units": 75.0,
    "safety": 1.10,
    "restore_minutes": 20.0,
    "cache_minutes": 5.0,
    "eval_export_minutes": 10.0,
    "session_losses": 1,
    "max_session_hours": 24.0,
    "min_epochs": 3,
    "max_epochs": 40,
}
FORMULA = (
    "minutes_per_epoch = (ceil(train_images / batch) * seconds_per_batch + val_seconds) / 60; "
    "available = train_units / units_per_hour * 60; "
    "overhead = sessions * restore_minutes + cache_minutes + eval_export_minutes + (sessions - 1) * minutes_per_epoch "
    "(one lost epoch for every session after the first); "
    "epochs = min(max_epochs, floor((available - overhead) / (minutes_per_epoch * safety))); "
    "sessions = ceil(hours / max_session_hours) + session_losses, iterated until stable"
)


# ---------------------------------------------------------------- planning (pure) ------------------


def epoch_minutes(train_images: int, batch: int, seconds_per_batch: float, val_seconds: float) -> float:
    return (math.ceil(train_images / batch) * seconds_per_batch + val_seconds) / 60


def plan_epochs(minutes_per_epoch: float, units_per_hour: float, budget: Mapping | None = None) -> dict:
    """Epoch count that fits the training budget (see FORMULA), with every number it used."""
    b = {**DEFAULT_BUDGET, **(budget or {})}
    available = b["train_units"] / units_per_hour * 60
    sessions = 1 + int(b["session_losses"])
    for _ in range(20):
        overhead = (sessions * b["restore_minutes"] + b["cache_minutes"] + b["eval_export_minutes"]
                    + (sessions - 1) * minutes_per_epoch)
        epochs = max(0, math.floor((available - overhead) / (minutes_per_epoch * b["safety"])))
        epochs = min(epochs, int(b["max_epochs"]))
        hours = (epochs * minutes_per_epoch * b["safety"] + overhead) / 60
        needed = max(1, math.ceil(hours / b["max_session_hours"])) + int(b["session_losses"])
        if needed <= sessions:
            break
        sessions = needed
    return {
        "epochs": epochs,
        "fits": epochs >= b["min_epochs"],
        "minutes_per_epoch": round(minutes_per_epoch, 2),
        "units_per_epoch": round(minutes_per_epoch / 60 * units_per_hour, 3),
        "units_per_hour": units_per_hour,
        "available_minutes": round(available, 1),
        "overhead_minutes": round(overhead, 1),
        "sessions": sessions,
        "predicted_hours": round(hours, 2),
        "predicted_units": round(hours * units_per_hour, 2),
        "predicted_units_without_losses": round((epochs * minutes_per_epoch + b["restore_minutes"] + b["cache_minutes"]
                                                 + b["eval_export_minutes"]) / 60 * units_per_hour, 2),
        "budget": b,
        "formula": FORMULA,
    }


def close_mosaic_for(epochs: int) -> int:
    """The pilots' share of no-mosaic epochs (2 of 16), clamped to 2..3 (never more than epochs - 1)."""
    return max(0, min(3, max(2, round(epochs * 2 / 16)), epochs - 1))


def resume_decision(*, result_status: str | None, phase: str, has_checkpoint: bool, epochs_done: int,
                    plan_epochs_value: int | None, requested_epochs: int | None, set_epochs: int | None,
                    fresh: bool) -> dict:
    """What `run` does on this VM. action: done | evaluate | resume | start | error. Never deletes.

    - `--fresh` starts over (the caller renames the old Drive run folder aside first).
    - A final result, or a training that ended (phase "trained" or all epochs in results.csv), is
      not trained again.
    - A checkpoint resumes with the epoch count frozen in plan.json; a different `--epochs` is ignored
      (noted); `--set-epochs N` re-targets the cosine schedule to N > epochs done.
    - A plan without a checkpoint (lost during epoch 1) starts again with the planned epochs.
    - Nothing at all starts with `requested_epochs`, which must be known."""
    if fresh:
        if not requested_epochs:
            return {"action": "error", "note": "--fresh needs --epochs or --units-per-hour"}
        return {"action": "start", "epochs": requested_epochs, "archive": has_checkpoint or plan_epochs_value is not None}
    if result_status == "finished":
        return {"action": "done", "epochs": plan_epochs_value}
    if phase in ("trained", "done"):
        return {"action": "evaluate", "epochs": plan_epochs_value}
    if has_checkpoint:
        if plan_epochs_value is None:
            return {"action": "error", "note": "a checkpoint without plan.json (not made by this runner); pass --fresh to set it aside"}
        epochs, note = plan_epochs_value, None
        if set_epochs:
            if set_epochs <= epochs_done:
                return {"action": "error", "note": f"--set-epochs {set_epochs} <= {epochs_done} epochs already done"}
            epochs = set_epochs
            note = f"re-targeted from {plan_epochs_value} to {set_epochs} epochs"
        elif requested_epochs and requested_epochs != plan_epochs_value:
            note = f"ignoring the requested {requested_epochs} epochs: the run is planned for {plan_epochs_value} (use --set-epochs)"
        if epochs_done >= epochs:
            return {"action": "evaluate", "epochs": epochs, "note": note}
        return {"action": "resume", "epochs": epochs, "retarget": epochs != plan_epochs_value, "note": note}
    if plan_epochs_value is not None:
        return {"action": "start", "epochs": set_epochs or plan_epochs_value, "archive": False}
    if not requested_epochs:
        return {"action": "error", "note": "no plan yet: pass --epochs N, or --units-per-hour U with a probe or --minutes-per-epoch"}
    return {"action": "start", "epochs": requested_epochs, "archive": False}


def stop_reason(moment: dt.datetime, train_end: dt.datetime, last_epoch_minutes: float, epoch: int, epochs: int,
                stop_requested: bool) -> str | None:
    """Why training should stop after `epoch`, or None to go on."""
    if epoch >= epochs:
        return None
    if stop_requested:
        return "pause requested (STOP file)"
    if moment + dt.timedelta(minutes=last_epoch_minutes * 1.05) > train_end:
        return f"the next epoch (~{last_epoch_minutes:.1f} min) would end after {iso(train_end)}"
    return None


def probe_entry_for(probe: Mapping, batch: int | None) -> dict | None:
    """The probe entry for `batch`, or the one with the lowest minutes per epoch when batch is None."""
    entries = [e for e in probe.get("batches", {}).values() if e.get("minutes_per_epoch")]
    if batch is not None:
        entries = [e for e in entries if int(e["batch"]) == int(batch)]
    return min(entries, key=lambda e: e["minutes_per_epoch"]) if entries else None


# ---------------------------------------------------------------- Colab helpers ---------------------


def apply_budget(budget: Mapping, overrides: list[str] | None) -> dict:
    """`budget` with `KEY=VALUE` overrides (keys of DEFAULT_BUDGET, values cast to their type)."""
    budget = dict(budget)
    for item in overrides or []:
        key, _, value = item.partition("=")
        if key not in DEFAULT_BUDGET:
            raise SystemExit(f"unknown budget key {key!r}; known: {sorted(DEFAULT_BUDGET)}")
        budget[key] = type(DEFAULT_BUDGET[key])(float(value))
    return budget


def load_config(path: str, budget_overrides: list[str] | None = None) -> dict:
    with open(path) as handle:
        config = json.load(handle)
    config["budget"] = apply_budget(config.get("budget", {}), budget_overrides)
    return config


def train_images_count(root: str) -> int:
    info = read_json(f"{root}/restore.json") or {}
    return int((info.get("images") or {}).get("train", 0))


def gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")


def resolve_workers(value) -> int:
    return os.cpu_count() or 8 if value in (None, "auto") else int(value)


def resolve_weights(config: dict) -> tuple[str, str]:
    """Local copy of the pilot's best.pt from Drive, or the COCO-pretrained fallback."""
    source = config["warm_start"]
    if os.path.exists(source):
        local = f"{LOCAL}/pretrained/{config['name']}-warm-start.pt"
        os.makedirs(os.path.dirname(local), exist_ok=True)
        shutil.copyfile(source, local)
        return local, source
    return config["fallback_weights"], f"fallback: {source} not found"


def patch_checkpoint(path: str, updates: dict) -> None:
    """Change train_args in an Ultralytics checkpoint (e.g. epochs) before resuming from it."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt["train_args"] = {**(ckpt.get("train_args") or {}), **updates}
    temporary = path + ".patch"
    torch.save(ckpt, temporary)
    os.replace(temporary, path)


def checkpoint_epoch(path: str) -> int:
    """The `epoch` stored in an Ultralytics checkpoint; -1 when stripped (no optimizer) or unreadable."""
    import torch

    try:
        return int(torch.load(path, map_location="cpu", weights_only=False).get("epoch", -1))
    except Exception:
        return -1


def resumable_last(local_dir: str, persist_dir: str) -> bool:
    """Make the local last.pt resumable. Ultralytics' final_eval strips last.pt (epoch -1, no optimizer)
    whenever training stops, also after a deadline or pause; the Drive copy made at the epoch end is not."""
    local, remote = f"{local_dir}/weights/last.pt", f"{persist_dir}/weights/last.pt"
    if os.path.exists(local) and checkpoint_epoch(local) >= 0:
        return True
    if os.path.exists(remote) and checkpoint_epoch(remote) >= 0:
        os.makedirs(os.path.dirname(local), exist_ok=True)
        shutil.copyfile(remote, local)
        return True
    return False


def probe_file(persist: str) -> str:
    return f"{persist}/{full.NAME}/probe/{slug(gpu_name())}.json"


def plan_from_args(args, config: dict, persist: str) -> dict | None:
    """The plan for a first start: explicit --epochs, or the budget formula with --units-per-hour and
    the minutes per epoch (given, or from this GPU's probe at --batch)."""
    budget = config.get("budget", {})
    if args.epochs:
        return {"epochs": args.epochs, "source": "manual --epochs", "budget": {**DEFAULT_BUDGET, **budget}}
    if not args.units_per_hour:
        return None
    minutes, source = args.minutes_per_epoch, "--minutes-per-epoch"
    if not minutes:
        probes = [read_json(f"{LOCAL}/probe-full.json"), read_json(probe_file(persist))]
        probe = next((p for p in probes if p and p.get("gpu") == gpu_name()), {})
        entry = probe_entry_for(probe, args.batch or config["train"]["batch"])
        if entry is None:
            raise SystemExit(f"no probe for {gpu_name()} at batch {args.batch or config['train']['batch']}: run probe or pass --minutes-per-epoch")
        minutes, source = entry["minutes_per_epoch"], f"probe {probe.get('gpu')} batch {entry['batch']} ({probe.get('time')})"
    plan = plan_epochs(float(minutes), float(args.units_per_hour), budget)
    plan["source"] = source
    if not plan["fits"]:
        raise SystemExit(f"budget too small on {gpu_name()}: {json.dumps(plan)}")
    return plan


# ---------------------------------------------------------------- run -------------------------------


def prepare_run(config: dict, args) -> dict:
    """Everything `run` decides before it trains, read-only (also used by `check`)."""
    name = config["name"]
    root = config["data_root"]
    ctx = {"name": name, "root": root, "data_yaml": f"{root}/joints.yaml", "restored": read_json(f"{root}/restore.json") or {},
           "local_dir": f"{LOCAL}/runs/{name}", "persist_dir": f"{args.persist}/runs/{name}",
           "result_path": f"{args.persist}/results/{name}.json", "result_local": f"{LOCAL}/results/{name}.json",
           "onnx_path": f"{args.persist}/export/{name}.onnx"}
    if not os.path.exists(ctx["data_yaml"]) or not (ctx["restored"].get("complete") or args.allow_partial):
        raise SystemExit(f"{root} is not a complete restore: run `python -m training.full restore` first")
    persist_dir, local_dir = ctx["persist_dir"], ctx["local_dir"]
    ctx["previous"] = read_json(ctx["result_path"]) or {}
    ctx["phase"] = (read_json(f"{persist_dir}/phase.json") or {}).get("phase", "train")
    ctx["plan"] = read_json(f"{persist_dir}/plan.json")
    ctx["has_checkpoint"] = os.path.exists(f"{persist_dir}/weights/last.pt") or os.path.exists(f"{local_dir}/weights/last.pt")
    ctx["rows"] = max(results_rows(f"{persist_dir}/results.csv"), results_rows(f"{local_dir}/results.csv"), key=len)
    needs_plan = args.fresh or not (ctx["plan"] and ctx["has_checkpoint"])
    ctx["requested"] = plan_from_args(args, config, args.persist) if needs_plan else None
    if ctx["requested"]:
        ctx["requested"].update(batch=args.batch or config["train"]["batch"], train_images=ctx["restored"].get("images", {}).get("train"))
    ctx["decision"] = resume_decision(
        result_status=ctx["previous"].get("status"), phase=ctx["phase"], has_checkpoint=ctx["has_checkpoint"],
        epochs_done=len(ctx["rows"]), plan_epochs_value=(ctx["plan"] or {}).get("epochs"),
        requested_epochs=(ctx["requested"] or {}).get("epochs") or args.epochs, set_epochs=args.set_epochs, fresh=args.fresh,
    )
    return ctx


def run_full(config: dict, args, status: Status) -> dict:
    import torch
    import ultralytics
    from ultralytics import YOLO

    from training.export import describe_onnx, export_onnx

    ctx = prepare_run(config, args)
    name, root, data_yaml, restored = ctx["name"], ctx["root"], ctx["data_yaml"], ctx["restored"]
    local_dir, persist_dir = ctx["local_dir"], ctx["persist_dir"]
    result_path, result_local, onnx_path = ctx["result_path"], ctx["result_local"], ctx["onnx_path"]
    previous, plan, rows, requested, decision = ctx["previous"], ctx["plan"], ctx["rows"], ctx["requested"], ctx["decision"]
    status.event("decision", f"{name}: {json.dumps(decision)}")
    if decision["action"] == "error":
        raise SystemExit(decision["note"])
    if decision["action"] == "done":
        write_json(result_local, previous)  # the watcher pulls the local copy
        return previous
    if decision.get("archive"):
        stamp = f"aside-{now():%Y%m%d-%H%M%S}"
        aside = f"{persist_dir}.{stamp}"
        if os.path.exists(persist_dir):
            os.rename(persist_dir, aside)
        if os.path.exists(result_path):  # an old final result must not end the new run
            os.rename(result_path, result_path.replace(".json", f".{stamp}.json"))
        shutil.rmtree(local_dir, ignore_errors=True)
        status.event("reset", f"{name}: previous run and result moved aside ({stamp})")
        plan, rows = None, []
    epochs = int(decision.get("epochs") or (plan or {}).get("epochs") or len(rows))
    if decision["action"] == "start" and (plan is None or args.fresh):
        plan = dict(requested or {"epochs": epochs, "source": "plan.json"}, epochs=epochs, gpu=gpu_name(), time=iso(now()))
    elif plan is not None and plan.get("epochs") != epochs:
        plan = dict(plan, epochs=epochs, retargeted=iso(now()), retarget_note=decision.get("note"))
    if plan is not None:
        write_json(f"{persist_dir}/plan.json", plan)

    train_args = dict(config["train"])
    train_args["epochs"] = epochs
    if train_args.get("close_mosaic") == "auto":
        train_args["close_mosaic"] = close_mosaic_for(epochs)
    train_args["workers"] = resolve_workers(train_args.get("workers"))
    if args.batch:
        train_args["batch"] = args.batch
    record = {
        "name": name,
        "task": config["task"],
        "session": args.session,
        "host": socket.gethostname(),
        "data": data_yaml,
        "restore": restored,
        "plan": plan,
        "decision": decision,
        "train_args": train_args,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "gpu": gpu_name(),
        "cpus": os.cpu_count(),
        "started": iso(now()),
        "status": "running",
    }
    hard = parse_iso(args.hard_deadline)
    train_end = min(parse_iso(args.deadline), hard - dt.timedelta(minutes=float(config.get("budget", {}).get("eval_export_minutes", 10))))
    stop = {"reason": None, "pause": False}
    epoch_clock = {"time": time.time(), "last": len(rows), "cache_saved": False}
    every = int(config.get("event_every_epochs", 1))
    key_pose = "metrics/mAP50-95(P)"

    def on_fit_epoch_end(trainer):
        epoch = trainer.epoch + 1
        if epoch <= epoch_clock["last"] or len(results_rows(f"{local_dir}/results.csv")) < epoch:
            # Ultralytics' final_eval calls this hook again with epoch + 1 after training ends; a real
            # epoch end has its row in results.csv already (save_metrics runs before the hook)
            return
        epoch_clock["last"] = epoch
        seconds = time.time() - epoch_clock["time"]
        epoch_clock["time"] = time.time()
        metrics = {k: round(float(v), 5) for k, v in (trainer.metrics or {}).items()}
        try:
            copy_checkpoints(local_dir, persist_dir)
        except OSError as error:
            status.event("error", f"{name}: checkpoint copy to Drive failed: {error}")
        if not epoch_clock["cache_saved"]:
            epoch_clock["cache_saved"] = save_label_caches(root, restored)
        status.data["current"] = {"run": name, "epoch": epoch, "epochs": epochs, "epoch_seconds": round(seconds, 1),
                                  "metrics": metrics, "batch": getattr(trainer, "batch_size", None)}
        if epoch == 1 or epoch % every == 0 or epoch == epochs:
            eta = now() + dt.timedelta(seconds=seconds * (epochs - epoch))
            status.event("epoch", f"{name} epoch {epoch}/{epochs} ({seconds / 60:.1f} min) pose mAP50-95={metrics.get(key_pose)} "
                                  f"box={metrics.get('metrics/mAP50-95(B)')}; training ends ~{iso(eta)}")
        else:
            status.save()
        reason = stop_reason(now(), train_end, seconds / 60, epoch, epochs, os.path.exists(f"{persist_dir}/STOP"))
        if reason:
            stop["reason"] = reason
            stop["pause"] = os.path.exists(f"{persist_dir}/STOP")
            trainer.stop = True
            status.event("deadline" if not stop["pause"] else "pause", f"{name}: stopping after epoch {epoch}/{epochs}: {reason}")

    os.makedirs(f"{LOCAL}/pretrained", exist_ok=True)
    os.chdir(f"{LOCAL}/pretrained")  # pretrained weights download here
    started = time.time()
    if decision["action"] in ("start", "resume"):
        if decision["action"] == "resume":
            if not (restore_checkpoints(local_dir, persist_dir) and resumable_last(local_dir, persist_dir)):
                raise SystemExit(f"{name}: no resumable last.pt locally or on Drive ({persist_dir}/weights); "
                                 "check the Drive copy, or start over with --fresh")
            if decision.get("retarget"):
                patch_checkpoint(f"{local_dir}/weights/last.pt", {"epochs": epochs})
            status.event("resume", f"{name}: resuming from last.pt ({len(rows)}/{epochs} epochs done) on {gpu_name()}"
                                   + (f"; {decision['note']}" if decision.get("note") else ""))
            model = YOLO(f"{local_dir}/weights/last.pt")
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            # Ultralytics lets a resume change these (not epochs: that is the checkpoint patch above)
            overrides = {"workers": train_args["workers"], "close_mosaic": train_args["close_mosaic"]}
            if args.batch:
                overrides["batch"] = args.batch
            model.train(resume=True, data=data_yaml, **overrides)
        else:
            shutil.rmtree(local_dir, ignore_errors=True)
            weights, source = resolve_weights(config)
            record["weights"], record["warm_start"] = weights, source
            plan["weights"] = source
            write_json(f"{persist_dir}/plan.json", plan)
            status.event("start", f"{name}: {epochs} epochs from {source}, batch {train_args['batch']}, "
                                  f"workers {train_args['workers']}, close_mosaic {train_args['close_mosaic']}, on {gpu_name()}")
            model = YOLO(weights)
            model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
            model.train(data=data_yaml, project=f"{LOCAL}/runs", name=name, exist_ok=True, **train_args)
        if stop["reason"] is None:
            copy_checkpoints(local_dir, persist_dir)  # the stripped final weights
            write_json(f"{persist_dir}/phase.json", {"phase": "trained"})
    else:
        restore_checkpoints(local_dir, persist_dir)
    record["weights"] = record.get("weights") or (plan or {}).get("weights")
    record["train_seconds_this_process"] = round(time.time() - started, 1)
    rows = results_rows(f"{local_dir}/results.csv")
    record["per_epoch"] = rows
    record["epochs_done"] = len(rows)
    record["train_seconds_total"] = rows[-1].get("time") if rows else None
    if rows and record["train_seconds_total"]:
        record["minutes_per_epoch_measured"] = round(record["train_seconds_total"] / 60 / len(rows), 2)
        if (plan or {}).get("units_per_hour"):
            record["training_units_estimate"] = round(record["train_seconds_total"] / 3600 * plan["units_per_hour"], 2)
    if stop["pause"]:
        record.update(status="paused", paused=iso(now()), stop_reason=stop["reason"])
        write_json(f"{persist_dir}/paused.json", record)
        return record

    best = f"{local_dir}/weights/best.pt"
    status.event("evaluate", f"{name}: val and test splits with best.pt, then ONNX export")
    model = YOLO(best)
    names = model.names
    record["names"] = names
    record["resolved_train_args"] = (getattr(model, "ckpt", None) or {}).get("train_args")
    for split in ("val", "test"):
        result = model.val(
            data=data_yaml, split=split, imgsz=train_args["imgsz"], batch=train_args.get("batch", 32),
            plots=False, project=f"{LOCAL}/val", name=f"{name}-{split}", exist_ok=True, verbose=False,
        )
        record[split] = metrics_of(result, config["task"], names)
    record["export_args"] = export_onnx(best, onnx_path, int(train_args["imgsz"]))
    record["onnx"] = describe_onnx(onnx_path, tuple(config.get("export_check_sizes", (320, 416, 512))))
    pilot = read_json(f"{args.persist}/results/{config.get('pilot_name', 'joints-yolo26n')}.json") or {}
    if pilot.get("test"):
        record["pilot_test"] = {"name": pilot.get("name"), "results": pilot["test"].get("results"), "pose": pilot["test"].get("pose")}
    record.update(status="interrupted" if stop["reason"] else "finished", finished=iso(now()), stop_reason=stop["reason"])
    write_json(result_local, record)
    write_json(result_path, record)
    if not stop["reason"]:
        write_json(f"{persist_dir}/phase.json", {"phase": "done"})
    return record


def cmd_check(args) -> None:
    """Preflight on the GPU VM before launching `run`: what it would do, with which plan. No writes."""
    config = load_config(args.config, args.budget)
    ctx = prepare_run(config, args)
    disk = shutil.disk_usage(config["data_root"])
    report = {
        "gpu": gpu_name(), "cpus": os.cpu_count(), "free_disk_gb": round(disk.free / 1e9, 1),
        "restore": {k: ctx["restored"].get(k) for k in ("complete", "images", "caches_restored", "train_encode")},
        "warm_start_on_drive": os.path.exists(config["warm_start"]),
        "decision": ctx["decision"], "plan_on_drive": ctx["plan"], "epochs_done": len(ctx["rows"]),
        "new_plan": {k: v for k, v in (ctx["requested"] or {}).items() if k not in ("formula", "budget")} or None,
    }
    print("CHECK", json.dumps(report, indent=1), flush=True)
    if ctx["decision"]["action"] == "error":
        raise SystemExit(ctx["decision"]["note"])


def save_label_caches(root: str, restored: Mapping) -> bool:
    """Copy Ultralytics' label caches to Drive under the restore key, so the next VM skips the scan."""
    if not restored.get("complete") or not restored.get("cache_dir"):
        return True
    saved = False
    for split in ("train", "val", "test"):
        source = f"{root}/joints/labels/{split}.cache"
        target = f"{restored['cache_dir']}/{split}.cache"
        if os.path.exists(source) and not os.path.exists(target):
            try:
                full.copy_to_drive(source, target)
                saved = True
            except full.DriveWriteError as error:
                print(f"label cache not saved: {error}", flush=True)
                return False
    return saved or os.path.exists(f"{restored['cache_dir']}/train.cache")


def cmd_run(args) -> None:
    config = load_config(args.config, args.budget)
    if args.persist.startswith(full.DRIVE_ROOT):
        full.wait_for_drive(args.wait_minutes)
    name = config["name"]
    defer = os.environ.get("HG_DEFER_DONE") == "1"
    status = Status(args.session, args.persist, [name])
    status.data["state"] = "running"
    status.event("launch", f"session {args.session}: {name} on {gpu_name()} ({os.cpu_count()} CPUs), deadline {args.deadline}, hard {args.hard_deadline}")
    failures_path = f"{args.persist}/runs/{name}/failures.json"
    try:
        record = run_full(config, args, status)
    except SystemExit as error:  # a deliberate stop (bad state, budget): needs the supervisor
        error_file = f"{LOCAL}/results/{name}.error.json"
        write_json(error_file, {"name": name, "error": str(error.code), "time": iso(now())})
        status.data["finished"][name] = {"status": "error", "error": str(error.code)[:300], "error_file": error_file}
        status.event("error", f"{name}: {str(error.code)[:300]}")
        status.data["state"] = "uploading" if defer else "done"
        status.save()
        raise
    except Exception as error:
        trace = traceback.format_exc()
        rows = results_rows(f"{args.persist}/runs/{name}/results.csv")
        failures = read_json(failures_path) or {}
        count = failures.get("count", 0) + 1 if failures.get("epochs_done") == len(rows) else 1
        error_record = {"name": name, "error": str(error), "trace": trace, "time": iso(now()), "epochs_done": len(rows), "count": count}
        write_json(f"{LOCAL}/results/{name}.error.json", error_record)
        try:
            write_json(failures_path, error_record)
            write_json(f"{args.persist}/results/{name}.error.json", error_record)
        except OSError:
            pass
        status.event("error", f"{name}: {type(error).__name__}: {str(error)[:200]} (failure {count} without progress)")
        if count >= 3:  # the same wall three times: stop restarting, the supervisor decides
            status.data["finished"][name] = {"status": "error", "error": f"{type(error).__name__}: {error}"[:300],
                                             "error_file": f"{LOCAL}/results/{name}.error.json"}
            status.data["state"] = "uploading" if defer else "done"
            status.save()
        raise
    status.data["current"] = None
    if record.get("status") == "paused":
        status.data["finished"][name] = {"status": "paused", "epochs_done": record.get("epochs_done")}
        status.event("paused", f"{name}: paused after {record.get('epochs_done')} epochs; delete {args.persist}/runs/{name}/STOP and relaunch to resume")
    else:
        test = (record.get("test") or {}).get("results", {})
        status.data["finished"][name] = {"status": record["status"], "result": f"{LOCAL}/results/{name}.json",
                                         "onnx": f"{args.persist}/export/{name}.onnx"}
        status.event(record["status"], f"{name}: {record.get('epochs_done')} epochs, test pose mAP50-95={test.get('metrics/mAP50-95(P)')}, "
                                       f"box mAP50-95={test.get('metrics/mAP50-95(B)')}, onnx {record.get('onnx', {}).get('bytes', 0) / 1e6:.1f} MB")
    status.data["state"] = "uploading" if defer else "done"
    status.event("state", f"session {args.session}: {status.data['state']}")


# ---------------------------------------------------------------- probe -----------------------------


def make_probe_data(root: str, out: str, train_images: int) -> str:
    """Hardlinked copy of `train_images` train images and all val images, with their own label caches
    (a probe on the real folders would overwrite the full run's train.cache)."""
    for split, limit in (("train", train_images), ("val", None)):
        images = sorted(os.listdir(f"{root}/joints/images/{split}"))[:limit]
        for sub in ("images", "labels"):
            os.makedirs(f"{out}/joints/{sub}/{split}", exist_ok=True)
        for image in images:
            stem = image[:-4]
            for source, target in ((f"{root}/joints/images/{split}/{image}", f"{out}/joints/images/{split}/{image}"),
                                   (f"{root}/joints/labels/{split}/{stem}.txt", f"{out}/joints/labels/{split}/{stem}.txt")):
                if not os.path.exists(target):
                    os.link(source, target)
    with open(f"{root}/joints.yaml") as handle:
        text = handle.read().replace(f"path: {root}/", f"path: {out}/").replace("test: images/test\n", "")
    with open(f"{out}/joints.yaml", "w") as handle:
        handle.write(text)
    return f"{out}/joints.yaml"


def cmd_probe(args) -> None:
    import torch
    from ultralytics import YOLO

    config = load_config(args.config, args.budget)
    root = config["data_root"]
    total_train = args.train_images or full_train_total(args)
    data_yaml = make_probe_data(root, f"{LOCAL}/probe-data", args.probe_images)
    out_path = f"{LOCAL}/probe-full.json"
    out = read_json(out_path) or {}
    if out.get("gpu") != gpu_name():
        out = {}
    out.update(gpu=gpu_name(), cpus=os.cpu_count(), host=socket.gethostname(), time=iso(now()),
               full_train_images=total_train, probe_images=args.probe_images)
    out.setdefault("batches", {})
    os.makedirs(f"{LOCAL}/pretrained", exist_ok=True)
    os.chdir(f"{LOCAL}/pretrained")
    workers = resolve_workers(config["train"].get("workers"))
    for batch in [int(b) for b in args.batches.split(",")]:
        if str(batch) in out["batches"] and not args.again:
            continue
        train_args = dict(config["train"], epochs=1, batch=batch, workers=workers, close_mosaic=0, warmup_epochs=0,
                          cos_lr=False, val=True, plots=False)
        stamps: list[float] = []
        marks: dict = {}
        model = YOLO(config["fallback_weights"])
        model.add_callback("on_train_batch_end", lambda trainer: stamps.append(time.time()))
        model.add_callback("on_train_epoch_end", lambda trainer: marks.update(train_end=time.time(), batch=trainer.batch_size))
        model.add_callback("on_fit_epoch_end", lambda trainer: marks.setdefault("val_end", time.time()))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        try:
            model.train(data=data_yaml, project=f"{LOCAL}/probe-full", name=f"b{batch}", exist_ok=True, **train_args)
        except Exception as error:  # e.g. out of memory: record and try the next size
            out["batches"][str(batch)] = {"batch": batch, "error": f"{type(error).__name__}: {error}"[:300]}
            write_json(out_path, out)
            print("PROBE", batch, out["batches"][str(batch)], flush=True)
            continue
        steady = stamps[args.skip:]
        per_batch = (steady[-1] - steady[0]) / max(1, len(steady) - 1)
        used_batch = int(marks.get("batch") or batch)
        val_seconds = marks["val_end"] - marks["train_end"]
        entry = {
            "batch": used_batch,
            "batch_asked": batch,
            "seconds_per_batch": round(per_batch, 4),
            "images_per_second": round(used_batch / per_batch, 1),
            "val_seconds": round(val_seconds, 1),
            "minutes_per_epoch": round(epoch_minutes(total_train, used_batch, per_batch, val_seconds), 2),
            "batches_measured": len(steady),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
            "wall_seconds": round(time.time() - start, 1),
        }
        if args.units_per_hour:
            entry["plan"] = plan_epochs(entry["minutes_per_epoch"], args.units_per_hour, config.get("budget"))
        out["batches"][str(batch)] = entry
        write_json(out_path, out)
        print("PROBE", batch, json.dumps(entry), flush=True)
    try:
        full.copy_to_drive(out_path, probe_file(args.persist))
    except full.DriveWriteError as error:
        print(f"probe not copied to Drive: {error}", flush=True)
    print("PROBE SUMMARY", json.dumps({k: {f: v.get(f) for f in ("batch", "seconds_per_batch", "images_per_second", "minutes_per_epoch",
                                                                   "gpu_peak_gb", "error")} for k, v in out["batches"].items()}), flush=True)


def full_train_total(args) -> int:
    """Train images of the complete full-v1 (from the marker on Drive), for a probe on a partial restore."""
    config = load_config(args.config)
    drive_dir = (read_json(f"{config['data_root']}/restore.json") or {}).get("drive_dir") or f"{args.persist}/{full.NAME}"
    marker = read_json(f"{drive_dir}/marker.json")
    if not marker:
        raise SystemExit("no full-v1 marker on Drive: pass --train-images")
    return sum(s["counts"].get("train", 0) for s in marker["plan"]) - sum(len(e.get("skipped", [])) for e in marker["shards"].values())


# ---------------------------------------------------------------- plan (anywhere) -------------------


def cmd_plan(args) -> None:
    config = load_config(args.config) if os.path.exists(args.config) else {}
    budget = apply_budget(config.get("budget", {}), args.budget)
    if args.train_units:
        budget["train_units"] = args.train_units
    rows = []
    if args.minutes_per_epoch:
        rows.append(("given", args.minutes_per_epoch))
    if args.probe:
        probe = read_json(args.probe) or {}
        for key, entry in sorted(probe.get("batches", {}).items(), key=lambda kv: int(kv[0])):
            if entry.get("minutes_per_epoch") and (args.batch is None or int(entry["batch"]) == args.batch):
                rows.append((f"{probe.get('gpu')} batch {entry['batch']}", entry["minutes_per_epoch"]))
    if args.seconds_per_batch:
        rows.append((f"batch {args.batch}", epoch_minutes(args.train_images, args.batch, args.seconds_per_batch, args.val_seconds)))
    if not rows:
        raise SystemExit("give --probe, --minutes-per-epoch, or --seconds-per-batch with --batch and --train-images")
    for label, minutes in rows:
        print(label, json.dumps({k: v for k, v in plan_epochs(minutes, args.units_per_hour, budget).items() if k not in ("formula", "budget")}))
    print("formula:", FORMULA)
    print("budget:", json.dumps({**DEFAULT_BUDGET, **budget}))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m training.full_train")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--session", required=True)
    run.add_argument("--deadline", required=True, help="UTC ISO time; no epoch starts that would end after it")
    run.add_argument("--hard-deadline", required=True, help="UTC ISO time; evaluation and export must end before it")
    run.add_argument("--wait-minutes", type=float, default=120)
    run.add_argument("--runs", default=None, help="accepted from the keep-alive cell; unused")
    check = sub.add_parser("check", help="preflight on the GPU VM: what run would do with these arguments")
    for each in (run, check):
        each.add_argument("--config", default=CONFIG)
        each.add_argument("--persist", default=DRIVE)
        each.add_argument("--epochs", type=int, default=None, help="first start only: explicit epoch count")
        each.add_argument("--units-per-hour", type=float, default=None, help="first start: plan epochs from the budget")
        each.add_argument("--minutes-per-epoch", type=float, default=None, help="with --units-per-hour; default: this GPU's probe")
        each.add_argument("--batch", type=int, default=None, help="override the config batch (also on resume)")
        each.add_argument("--set-epochs", type=int, default=None, help="resume with a new epoch count (re-targets cosine LR)")
        each.add_argument("--fresh", action="store_true", help="move the Drive run aside and start over")
        each.add_argument("--allow-partial", action="store_true", help="train on a partial restore (tests only)")
    budget_help = "override a budget value, e.g. restore_minutes=30 (repeatable)"
    for each in (run, check):
        each.add_argument("--budget", action="append", default=[], help=budget_help)
    probe = sub.add_parser("probe")
    probe.add_argument("--config", default=CONFIG)
    probe.add_argument("--persist", default=DRIVE)
    probe.add_argument("--batches", default="32,64,128")
    probe.add_argument("--probe-images", type=int, default=12800, help="train images in each probe epoch")
    probe.add_argument("--skip", type=int, default=15, help="warm-up batches left out of the timing")
    probe.add_argument("--train-images", type=int, default=None, help="full train size (default: from the marker)")
    probe.add_argument("--units-per-hour", type=float, default=None)
    probe.add_argument("--again", action="store_true", help="re-measure batch sizes already in probe-full.json")
    probe.add_argument("--budget", action="append", default=[], help=budget_help)
    plan = sub.add_parser("plan")
    plan.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "full_config.json"))
    plan.add_argument("--units-per-hour", type=float, required=True)
    plan.add_argument("--probe", default=None, help="probe JSON (probe-full.json)")
    plan.add_argument("--batch", type=int, default=None)
    plan.add_argument("--minutes-per-epoch", type=float, default=None)
    plan.add_argument("--seconds-per-batch", type=float, default=None)
    plan.add_argument("--val-seconds", type=float, default=0.0)
    plan.add_argument("--train-images", type=int, default=None)
    plan.add_argument("--train-units", type=float, default=None, help="override budget.train_units")
    plan.add_argument("--budget", action="append", default=[], help=budget_help)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "check":
        cmd_check(args)
    elif args.cmd == "probe":
        cmd_probe(args)
    else:
        cmd_plan(args)


if __name__ == "__main__":
    main()
