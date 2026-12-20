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
    full_train.main(["plan", "--probe", str(path), "--units-per-hour", "1.76"])
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith("Tesla T4 batch 64 ")
    assert json.loads(first.split(" ", 4)[4])["epochs"] == 18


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
    assert set(config["budget"]) == set(full_train.DEFAULT_BUDGET)
    assert config["warm_start"].endswith("hand-gesture/runs/joints-yolo26n/weights/best.pt")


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
