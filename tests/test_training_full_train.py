"""training.full_train: epochs from the unit budget, resume decisions, stop rule, probe lookup, plan CLI;
and the watcher's use of a runner's local error file."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os

import pytest

from training import full_train

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_epoch_minutes_counts_partial_batches_and_validation():
    assert full_train.epoch_minutes(1000, 64, 0.6, 30) == pytest.approx((16 * 0.6 + 30) / 60)


def test_plan_epochs_t4_like_numbers_and_their_record():
    plan = full_train.plan_epochs(112.0, 1.76)
    # available 75/1.76*60 = 2556.8 min; three sessions (41 h > 24 h, plus one loss):
    # overhead 3*20 + 5 + 10 + 2*112 = 299; floor((2556.8 - 299) / (112 * 1.1)) = 18
    assert plan["sessions"] == 3 and plan["overhead_minutes"] == pytest.approx(299.0)
    assert plan["epochs"] == 18 and plan["fits"]
    assert plan["predicted_units"] <= 75
    assert plan["units_per_epoch"] == pytest.approx(112 / 60 * 1.76, abs=1e-3)
    assert "floor((available - overhead)" in plan["formula"] and plan["budget"]["train_units"] == 75


def test_plan_epochs_fast_gpu_needs_fewer_sessions_and_is_clamped():
    plan = full_train.plan_epochs(20.0, 11.0)
    assert plan["sessions"] == 2
    assert plan["epochs"] == int((75 / 11 * 60 - (2 * 20 + 5 + 10 + 20)) // (20 * 1.1))
    assert full_train.plan_epochs(1.0, 1.0)["epochs"] == 40  # max_epochs
    tiny = full_train.plan_epochs(300.0, 13.0)
    assert not tiny["fits"]


def test_plan_epochs_budget_overrides():
    base = full_train.plan_epochs(60.0, 4.8)
    more = full_train.plan_epochs(60.0, 4.8, {"train_units": 100})
    no_losses = full_train.plan_epochs(60.0, 4.8, {"session_losses": 0})
    assert more["epochs"] > base["epochs"] and no_losses["epochs"] > base["epochs"]


@pytest.mark.parametrize(("epochs", "expected"), [(1, 0), (2, 1), (3, 2), (16, 2), (20, 2), (24, 3), (40, 3)])
def test_close_mosaic_follows_the_pilot_share(epochs, expected):
    assert full_train.close_mosaic_for(epochs) == expected


def _decide(**overrides):
    args = {"result_status": None, "phase": "train", "has_checkpoint": False, "epochs_done": 0, "plan_epochs_value": None,
            "requested_epochs": None, "set_epochs": None, "fresh": False}
    args.update(overrides)
    return full_train.resume_decision(**args)


def test_resume_decision_first_start_needs_an_epoch_count():
    assert _decide()["action"] == "error"
    assert _decide(requested_epochs=18) == {"action": "start", "epochs": 18, "archive": False}


def test_resume_decision_resumes_with_the_frozen_plan_never_the_new_request():
    decision = _decide(has_checkpoint=True, epochs_done=5, plan_epochs_value=18, requested_epochs=12)
    assert decision["action"] == "resume" and decision["epochs"] == 18 and not decision["retarget"]
    assert "ignoring the requested 12" in decision["note"]


def test_resume_decision_set_epochs_retargets_but_not_below_progress():
    decision = _decide(has_checkpoint=True, epochs_done=5, plan_epochs_value=18, set_epochs=14)
    assert decision["action"] == "resume" and decision["epochs"] == 14 and decision["retarget"]
    assert _decide(has_checkpoint=True, epochs_done=5, plan_epochs_value=18, set_epochs=5)["action"] == "error"


def test_resume_decision_finished_and_trained_runs_are_not_trained_again():
    assert _decide(result_status="finished", has_checkpoint=True, plan_epochs_value=18)["action"] == "done"
    assert _decide(phase="trained", has_checkpoint=True, plan_epochs_value=18)["action"] == "evaluate"
    assert _decide(has_checkpoint=True, epochs_done=18, plan_epochs_value=18)["action"] == "evaluate"
    # an interrupted (deadline) result is resumable
    assert _decide(result_status="interrupted", has_checkpoint=True, epochs_done=9, plan_epochs_value=18)["action"] == "resume"


def test_resume_decision_plan_without_checkpoint_restarts_with_the_plan():
    assert _decide(plan_epochs_value=18, requested_epochs=12) == {"action": "start", "epochs": 18, "archive": False}


def test_resume_decision_foreign_checkpoint_and_fresh():
    assert _decide(has_checkpoint=True, epochs_done=3)["action"] == "error"
    assert _decide(has_checkpoint=True, plan_epochs_value=18, fresh=True, requested_epochs=10) == {
        "action": "start", "epochs": 10, "archive": True}
    assert _decide(fresh=True)["action"] == "error"


def test_stop_reason_looks_one_epoch_ahead():
    end = dt.datetime(2026, 12, 21, 12, 0, tzinfo=dt.timezone.utc)
    early = end - dt.timedelta(hours=3)
    late = end - dt.timedelta(minutes=100)
    assert full_train.stop_reason(early, end, 120, 3, 18, False) is None
    assert "would end after" in full_train.stop_reason(late, end, 120, 3, 18, False)
    assert full_train.stop_reason(late, end, 120, 18, 18, False) is None  # last epoch: evaluation follows
    assert full_train.stop_reason(early, end, 120, 3, 18, True) == "pause requested (STOP file)"


def test_probe_entry_for_a_batch_or_the_fastest():
    probe = {"batches": {"32": {"batch": 32, "minutes_per_epoch": 120.0}, "64": {"batch": 64, "minutes_per_epoch": 100.0},
                         "128": {"batch": 128, "error": "OutOfMemoryError"}}}
    assert full_train.probe_entry_for(probe, 32)["minutes_per_epoch"] == 120.0
    assert full_train.probe_entry_for(probe, None)["batch"] == 64
    assert full_train.probe_entry_for(probe, 128) is None


def test_plan_command_reads_a_probe_file(tmp_path, capsys):
    probe = {"gpu": "Tesla T4", "batches": {"64": {"batch": 64, "minutes_per_epoch": 112.0}}}
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(probe))
    full_train.main(["plan", "--run", "joints-yolo26n-full", "--probe", str(path), "--units-per-hour", "1.76",
                     "--budget", "train_units=75"])
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith("Tesla T4 batch 64 ")
    assert json.loads(first.split(" ", 4)[4])["epochs"] == 18
    # without the override, the run's own share from the config
    full_train.main(["plan", "--run", "joints-yolo26n-full", "--probe", str(path), "--units-per-hour", "1.76"])
    lines = capsys.readouterr().out.splitlines()
    plan = json.loads(lines[0].split(" ", 4)[4])
    assert json.loads(lines[-1].split(" ", 1)[1])["train_units"] == 54.0
    assert plan["predicted_units"] <= 54.0 and plan["epochs"] < 18


def test_budget_overrides_are_typed_and_checked():
    budget = full_train.apply_budget({"train_units": 75.0}, ["restore_minutes=30", "session_losses=2"])
    assert budget == {"train_units": 75.0, "restore_minutes": 30.0, "session_losses": 2}
    with pytest.raises(SystemExit, match="unknown budget key"):
        full_train.apply_budget({}, ["restore=30"])


def test_config_is_valid_and_keeps_the_pilot_augmentation():
    config = json.load(open(os.path.join(REPO, "training", "full_config.json")))
    pilot = json.load(open(os.path.join(REPO, "training", "pilot_config.json")))
    for key in ("imgsz", "seed", "optimizer", "lr0", "momentum", "weight_decay", "hsv_h", "hsv_s", "hsv_v", "degrees",
                "translate", "scale", "shear", "perspective", "flipud", "fliplr", "mosaic", "mixup", "amp"):
        assert config["train"][key] == pilot["train"][key], key
    assert config["train"]["cos_lr"] is True and config["train"]["warmup_epochs"] == 1
    assert config["train"]["close_mosaic"] == "auto" and config["train"]["workers"] == "auto"
    assert set(config["budget"]) | {"train_units"} == set(full_train.DEFAULT_BUDGET)
    assert set(config["runs"]) == {"joints-yolo26n-full", "joints-yolo26s-full"}
    for size in ("n", "s"):
        run = full_train.load_config(os.path.join(REPO, "training", "full_config.json"), f"joints-yolo26{size}-full")
        assert run["name"] == f"joints-yolo26{size}-full" and run["pilot_name"] == f"joints-yolo26{size}"
        assert run["warm_start"] == f"/content/drive/MyDrive/hand-gesture/runs/joints-yolo26{size}/weights/best.pt"
        assert run["fallback_weights"] == f"yolo26{size}-pose.pt"
        assert set(run["budget"]) == set(full_train.DEFAULT_BUDGET) and run["train"] == config["train"]
    shares = {name: entry["budget"]["train_units"] for name, entry in config["runs"].items()}
    assert shares == {"joints-yolo26n-full": 54.0, "joints-yolo26s-full": 81.0}  # 135 of the 150, s costs 1.5x
    with pytest.raises(SystemExit, match="unknown run"):
        full_train.load_config(os.path.join(REPO, "training", "full_config.json"), "joints-yolo26m-full")


def test_watcher_pulls_a_runner_local_error_file(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("hg_watch", os.path.join(REPO, "training", "colab", "watch.py"))
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    pulled = []
    monkeypatch.setattr(watch, "RESULTS", str(tmp_path))

    def fake_download(session, remote, local):
        pulled.append(remote)
        open(local, "w").write("{}")
        return True

    monkeypatch.setattr(watch, "download", fake_download)
    args = type("Args", (), {"sessions": "hgfull", "pull_onnx": False})()
    watcher = watch.Watcher(args)
    status = {"persist": "/content/drive/MyDrive/hand-gesture",
              "finished": {"joints-yolo26n-full": {"status": "error", "error": "x",
                                                   "error_file": "/content/hg/results/joints-yolo26n-full.error.json"}}}
    assert watcher.pull_finished("hgfull", status)
    assert pulled == ["/content/hg/results/joints-yolo26n-full.error.json"]


def test_epochs_done_follow_the_epoch_column_not_the_row_count():
    assert full_train.epochs_done_of([]) == 0
    assert full_train.epochs_done_of([{"epoch": 1.0}, {"epoch": 2.0}]) == 2
    # a row lost between the last.pt and results.csv copies must not shift later epochs
    assert full_train.epochs_done_of([{"epoch": 1.0}, {"epoch": 3.0}]) == 3
    assert full_train.epochs_done_of([{"x": 1.0}, {"x": 2.0}]) == 2


def test_expected_epoch_minutes_takes_the_slower_of_plan_and_last_measured_epoch():
    rows = [{"time": 600.0}, {"time": 1260.0}, {"time": 90.0}, {"time": 780.0}]  # a resume restarts `time`
    assert full_train.expected_epoch_minutes({"minutes_per_epoch": 10.0}, rows) == 11.5
    assert full_train.expected_epoch_minutes({"minutes_per_epoch": 20.0}, rows) == 20.0
    assert full_train.expected_epoch_minutes({"epochs": 3}, [{"time": 60.0}]) == 1.0  # the first epoch's own time
    assert full_train.expected_epoch_minutes({"epochs": 3}, [{"epoch": 1.0}]) is None
    assert full_train.expected_epoch_minutes(None, []) is None


def test_a_rehearsal_name_overrides_the_config_name(tmp_path):
    path = os.path.join(os.path.dirname(full_train.__file__), "full_config.json")
    assert full_train.load_config(path, "joints-yolo26n-full")["name"] == "joints-yolo26n-full"
    config = full_train.load_config(path, "joints-yolo26n-full", ["train_units=10"], name="joints-yolo26n-full-rehearsal")
    assert config["name"] == "joints-yolo26n-full-rehearsal" and config["run"] == "joints-yolo26n-full"
    assert config["budget"]["train_units"] == 10.0 and config["eval_batch"] == 32


def test_units_for_epochs_is_the_smallest_share_that_reaches_the_count():
    units = full_train.units_for_epochs(18, 112.0, 1.76)
    assert full_train.plan_epochs(112.0, 1.76, {"train_units": units})["epochs"] >= 18
    assert full_train.plan_epochs(112.0, 1.76, {"train_units": units - 0.1})["epochs"] < 18
    with pytest.raises(ValueError):
        full_train.units_for_epochs(41, 112.0, 1.76)


def test_split_units_gives_both_runs_the_same_epochs_within_the_total():
    # T4-like: yolo26s costs 1.5x yolo26n per image (pilots: 10.12 vs 6.74 min per epoch)
    runs = {"joints-yolo26n-full": (112.0, 1.76), "joints-yolo26s-full": (168.0, 1.76)}
    split = full_train.split_units(135, runs)
    assert split["fits"] and split["assigned_units"] <= 135
    epochs = {name: entry["epochs"] for name, entry in split["runs"].items()}
    assert set(epochs.values()) == {split["epochs"]}
    for name, (minutes, rate) in runs.items():  # nobody could afford one more epoch for both
        entry = split["runs"][name]
        assert entry["minimum_units"] <= entry["train_units"] and entry["predicted_units"] <= entry["train_units"]
    more = sum(full_train.units_for_epochs(split["epochs"] + 1, m, u) for m, u in runs.values())
    assert more > 135
    shares = [split["runs"][n]["train_units"] for n in runs]
    assert 1.3 < shares[1] / shares[0] < 1.7
    assert not full_train.split_units(5, runs)["fits"]


def test_share_end_counts_the_run_s_other_sessions():
    start = dt.datetime(2026, 12, 21, 8, tzinfo=dt.timezone.utc)
    spend = {"sessions": {
        "hgfull-n/vm1": {"start": "2026-12-20T08:00:00Z", "last": "2026-12-20T18:00:00Z", "units_per_hour": 1.76},  # 17.6
        "hgfull-n2/vm2": {"start": "2026-12-21T08:00:00Z", "last": "2026-12-21T09:00:00Z", "units_per_hour": 1.76},  # this one
    }}
    assert round(full_train.session_units(spend["sessions"]["hgfull-n/vm1"]), 2) == 17.6
    end, others = full_train.share_end(spend, "hgfull-n2/vm2", start, 54.0, 1.76)
    assert round(others, 2) == 17.6
    assert end == start + dt.timedelta(hours=(54.0 - 17.6) / 1.76)
    end, others = full_train.share_end({}, "hgfull-n/vm1", start, 54.0, 1.76)  # first session
    assert others == 0 and end == start + dt.timedelta(hours=54.0 / 1.76)


def test_watcher_keeps_one_floor_for_two_training_sessions(monkeypatch):
    spec = importlib.util.spec_from_file_location("hg_watch2", os.path.join(REPO, "training", "colab", "watch.py"))
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    balances = iter([120.0, 100.0, 80.0, 44.0])
    running = {"state": "running", "persist": "/content/drive/MyDrive/hand-gesture", "events": [], "finished": {}}
    done_n = dict(running, state="done", finished={"joints-yolo26n-full": {
        "status": "finished", "result": "/content/hg/results/joints-yolo26n-full.json"}})
    statuses = {"hgfull-n": iter([running, done_n, done_n]), "hgfull-s": iter([running] * 5)}  # + the floor's final read
    calls = []
    monkeypatch.setattr(watch, "balance", lambda: next(balances))
    monkeypatch.setattr(watch, "live_sessions", lambda: {"hgfull-n", "hgfull-s"})
    monkeypatch.setattr(watch, "read_status", lambda session: next(statuses[session]))
    monkeypatch.setattr(watch, "download", lambda session, remote, local: calls.append(("pull", session)) or True)
    monkeypatch.setattr(watch, "colab", lambda *a, **k: calls.append((a[0], a[2] if len(a) > 2 else None)) or (0, "Status: RUNNING"))
    monkeypatch.setattr(watch.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(watch.os.path, "getsize", lambda path: 1000)
    args = type("Args", (), {"sessions": "hgfull-n,hgfull-s", "floor": 44.5, "interval": 300, "pull_onnx": False,
                             "balance_step": 1.0, "relaunch": True, "max_relaunches": 3, "once": False})()
    watch.Watcher(args).run()
    stops = [session for kind, session in calls if kind == "stop"]
    # n is stopped once its result is pulled (one poll after done); s keeps training until the shared floor
    assert stops == ["hgfull-n", "hgfull-s"]
    assert calls.index(("stop", "hgfull-n")) < calls.index(("stop", "hgfull-s"))
    assert ("pull", "hgfull-n") in calls and not any(kind == "exec" for kind, _ in calls)


def test_plan_epochs_never_drop_when_the_share_grows():
    # one more session (its restore and lost epoch) is used only when it allows more epochs
    for minutes in (20.0, 60.0, 112.0, 168.0, 300.0):
        previous = -1
        for tenth in range(10, 3000, 3):
            epochs = full_train.plan_epochs(minutes, 1.76, {"train_units": tenth / 10})["epochs"]
            assert epochs >= previous, (minutes, tenth / 10)
            previous = epochs
    plan = full_train.plan_epochs(112.0, 1.76, {"train_units": 44.7})
    assert plan["epochs"] == 10 and plan["sessions"] == 2


def test_split_gives_equal_epochs_over_a_sweep_of_speeds():
    for minutes in range(20, 201, 7):
        runs = {"n": (float(minutes), 1.76), "s": (minutes * 1.5, 1.76)}
        for total in (60, 135, 200):
            split = full_train.split_units(total, runs, {"restore_minutes": 30.0})
            if not split["runs"]:
                continue
            plans = {name: full_train.plan_epochs(m, u, {"restore_minutes": 30.0, "train_units": split["runs"][name]["train_units"]})
                     for name, (m, u) in runs.items()}
            assert {p["epochs"] for p in plans.values()} == {split["epochs"]}, (minutes, total)
            assert split["assigned_units"] <= total


def test_a_resume_changes_the_frozen_share_only_with_set_epochs():
    plan = {"epochs": 12, "budget": {"train_units": 54.0, "safety": 1.1}}
    assert full_train.share_update(plan, [], False) == (plan, None)
    assert full_train.share_update(plan, ["train_units=54"], False) == (plan, None)
    same, note = full_train.share_update(plan, ["restore_minutes=30", "train_units=60"], False)
    assert same is plan and "ignored" in note
    moved, note = full_train.share_update(plan, ["train_units=60"], True)
    assert moved["budget"] == {"train_units": 60.0, "safety": 1.1} and plan["budget"]["train_units"] == 54.0 and "-> 60.0" in note
