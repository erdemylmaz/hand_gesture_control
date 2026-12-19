"""The take script and its link to the app's poses, swipes and actions."""

import pytest

from benchmarks.clips.metrics import ACTIVATIONS, INTENDED
from benchmarks.clips.protocol import (
    DISTRACTOR,
    DISTRACTOR_PROMPTS,
    POSE,
    POSE_PROMPTS,
    REVIEW_SECONDS,
    SUPPORTED_PROTOCOLS,
    SWIPE_PROMPTS,
    POSE_TARGETS,
    REST,
    SWIPE,
    SWIPE_TARGETS,
    TWO_HANDS,
    build_script,
    script_seconds,
)
from src.vision.classifier import Pose
from src.vision.dynamic_gestures import SwipeDirection


def test_the_same_seed_gives_the_same_script_and_another_seed_another_order():
    assert build_script(7) == build_script(7)
    assert build_script(7) != build_script(8)


def test_default_script_covers_every_prompt_and_its_length():
    script = build_script(1)
    kinds = [(segment.kind, segment.target) for segment in script]
    for pose in POSE_TARGETS:
        assert kinds.count((POSE, pose)) == 3
    for swipe in SWIPE_TARGETS:
        assert kinds.count((SWIPE, swipe)) == 3
    assert sum(kind == REST for kind, _ in kinds) == 4
    assert sorted(target for kind, target in kinds if kind == DISTRACTOR) == sorted(DISTRACTOR_PROMPTS)
    assert sum(kind == TWO_HANDS for kind, _ in kinds) == 2
    # 24 poses x 7 s + 12 swipes x 7.5 s + 4 rests x 11 s + 6 distractors x 10 s + 2 x 7.5 s.
    assert script_seconds(script) == pytest.approx(377.0)
    assert script_seconds(script, REVIEW_SECONDS) == pytest.approx(377.0 + 48 * REVIEW_SECONDS)


@pytest.mark.parametrize("seed", range(40))
def test_a_take_opens_with_rest_and_no_prompt_follows_itself(seed):
    script = build_script(seed)
    assert script[0].kind == REST
    for before, after in zip(script, script[1:]):
        assert (before.kind, before.target) != (after.kind, after.target)


def test_repeat_numbers_count_each_prompt():
    script = build_script(2)
    pinches = [segment.repeat for segment in script if segment.target == "PINCH"]
    assert sorted(pinches) == [1, 2, 3]


def test_prompts_name_the_apps_poses_and_swipe_directions():
    assert set(POSE_TARGETS) == {pose.name for pose in Pose} - {"UNKNOWN"}
    assert set(SWIPE_TARGETS) == {direction.name for direction in SwipeDirection}
    assert set(POSE_PROMPTS) == set(POSE_TARGETS)
    assert set(SWIPE_PROMPTS) == set(SWIPE_TARGETS)


def test_every_prompt_but_pointing_has_an_intended_event():
    prompts = {(POSE, pose) for pose in POSE_TARGETS} | {(SWIPE, swipe) for swipe in SWIPE_TARGETS}
    assert set(INTENDED) == prompts - {(POSE, "POINTING")}
    # The internal states are intended outcomes but never count as activations.
    assert {"clutch", "swipe_armed"} & ACTIVATIONS == set()


def test_every_segment_has_english_and_turkish_text():
    for segment in build_script(5):
        prompt = segment.prompt
        assert prompt.title and prompt.title_tr and prompt.how and prompt.how_tr
        # Turkish capitals are written out: an upper-cased "i" would be "I", not "İ".
        assert prompt.title_tr == prompt.title_tr.upper() or "İ" in prompt.title_tr


def test_v1_files_stay_readable():
    assert SUPPORTED_PROTOCOLS == ("clips-v1", "clips-v2")
