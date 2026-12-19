"""What a take asks of the person in front of the camera: segment kinds, timings and the script.

A segment is cue (what comes next and how, with a countdown, hands down), active (do it)
and release (lower the hand). The three phases together are the segment's span; spans of
completed segments never overlap, and every event the app fires inside a span belongs to
that segment. A review screen follows each segment and waits for a key; it is not recorded
(takes filmed before it waited kept its frames as void "review" lines, in no span).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

PROTOCOL_VERSION = "clips-v2"
# Label files the readers accept. v2 changed only timings, prompts and the review screen; the
# label format is the same, and a v2 take may leave out skipped segments.
SUPPORTED_PROTOCOLS = ("clips-v1", PROTOCOL_VERSION)

POSE = "pose"
SWIPE = "swipe"
REST = "rest"
DISTRACTOR = "distractor"
TWO_HANDS = "two_hands"
KINDS = (POSE, SWIPE, REST, DISTRACTOR, TWO_HANDS)
HAND_PROMPTED = frozenset({POSE, SWIPE, TWO_HANDS})
IDLE = frozenset({REST, DISTRACTOR})  # Nothing should fire here.

# `Pose` member names from src/vision/classifier.py; a test keeps them in sync.
POSE_TARGETS = (
    "POINTING",
    "PINCH",
    "MIDDLE_PINCH",
    "FIST",
    "TWO_FINGER",
    "OPEN_PALM",
    "THUMBS_UP",
    "THREE_FINGER",
)
# `SwipeDirection` names, in the mirrored image the user sees: RIGHT is the user's right.
SWIPE_TARGETS = ("LEFT", "RIGHT", "UP", "DOWN")
REST_TARGET = "hands_out_of_view"
TWO_HANDS_TARGET = "both_open_palms"
# The distractor that asks for typing: the recorder ignores keys (but Esc) while it runs.
TYPING_DISTRACTOR = "type"


@dataclass(frozen=True)
class Prompt:
    """What the screen says, in English and Turkish. Turkish titles are written out in
    capitals here: `str.upper` would turn i into I, not İ."""

    title: str
    title_tr: str
    how: str
    how_tr: str


POSE_PROMPTS = {
    "POINTING": Prompt(
        "POINTING",
        "İŞARET PARMAĞI",
        "Index finger straight up, other fingers curled into the palm, palm facing the camera.",
        "İşaret parmağın yukarı, diğer parmaklar avucuna kapalı, avuç içi kameraya dönük.",
    ),
    "PINCH": Prompt(
        "PINCH",
        "ÇİMDİK",
        "Touch the tip of your thumb to the tip of your index finger. Other fingers relaxed, "
        "palm facing the camera.",
        "Başparmağının ucunu işaret parmağının ucuna değdir. Diğer parmaklar serbest, avuç içi "
        "kameraya dönük.",
    ),
    "MIDDLE_PINCH": Prompt(
        "MIDDLE PINCH",
        "ORTA PARMAK ÇİMDİK",
        "Touch the tip of your thumb to the tip of your middle finger. Index finger stays up, "
        "palm facing the camera.",
        "Başparmağının ucunu orta parmağının ucuna değdir. İşaret parmağın açık kalsın, avuç "
        "içi kameraya dönük.",
    ),
    "FIST": Prompt(
        "FIST",
        "YUMRUK",
        "Close all four fingers into the palm and fold the thumb over them.",
        "Dört parmağını avucuna kapat, başparmağını da üstlerine katla.",
    ),
    "TWO_FINGER": Prompt(
        "TWO FINGERS",
        "İKİ PARMAK",
        "Index and middle finger straight up, ring finger and pinky curled into the palm.",
        "İşaret ve orta parmağın yukarı, yüzük ve serçe parmağın avucuna kapalı.",
    ),
    "OPEN_PALM": Prompt(
        "OPEN PALM",
        "AÇIK AVUÇ",
        "All five fingers straight and spread, palm facing the camera.",
        "Beş parmağın düz ve aralıklı, avuç içi kameraya dönük.",
    ),
    "THUMBS_UP": Prompt(
        "THUMBS UP",
        "BAŞPARMAK YUKARI",
        "Thumb pointing straight up, the other four fingers curled into a fist.",
        "Başparmağın dik yukarı, diğer dört parmağın yumruk gibi kapalı.",
    ),
    "THREE_FINGER": Prompt(
        "THREE FINGERS",
        "ÜÇ PARMAK",
        "Index, middle and ring finger up; the pinky curled, held down by the thumb.",
        "İşaret, orta ve yüzük parmağın yukarı; serçe parmağın kapalı, başparmağın onu tutsun.",
    ),
}
_SWIPE_WORDS = {  # Title, where to, Turkish title, Turkish where to.
    "LEFT": ("SWIPE LEFT", "to your left", "SOLA KAYDIR", "soluna doğru"),
    "RIGHT": ("SWIPE RIGHT", "to your right", "SAĞA KAYDIR", "sağına doğru"),
    "UP": ("SWIPE UP", "upwards", "YUKARI KAYDIR", "yukarı doğru"),
    "DOWN": ("SWIPE DOWN", "downwards", "AŞAĞI KAYDIR", "aşağı doğru"),
}
SWIPE_PROMPTS = {
    direction: Prompt(
        title,
        title_tr,
        f"Open palm to the camera, hold it still about half a second, then one quick sweep "
        f"{where}, then lower the hand.",
        f"Avucunu kameraya aç, yarım saniye kadar sabit tut, sonra elini tek ve hızlı bir "
        f"hareketle {where_tr} savur ve indir.",
    )
    for direction, (title, where, title_tr, where_tr) in _SWIPE_WORDS.items()
}
REST_PROMPT = Prompt(
    "REST",
    "DİNLENME",
    "Hands down, out of the camera's view. Sit naturally and relax.",
    "Ellerin aşağıda, kameranın görüş alanı dışında. Doğal otur ve rahatla.",
)
TWO_HANDS_PROMPT = Prompt(
    "BOTH HANDS",
    "İKİ EL",
    "Raise both hands, open palms to the camera, fingers spread, and hold them still.",
    "İki elini kaldır, avuç içleri kameraya dönük, parmaklar açık; sabit tut.",
)
DISTRACTOR_PROMPTS = {
    "scratch_head": Prompt(
        "SCRATCH YOUR HEAD",
        "BAŞINI KAŞI",
        "Scratch your head as you naturally would.",
        "Başını doğal bir şekilde kaşı.",
    ),
    "drink": Prompt(
        "DRINK",
        "BİR ŞEY İÇ",
        "Drink from a cup or bottle (or pretend to), as you naturally would.",
        "Bardaktan ya da şişeden bir yudum iç (ya da içiyormuş gibi yap).",
    ),
    TYPING_DISTRACTOR: Prompt(
        "TYPE ON THE KEYBOARD",
        "KLAVYEDE YAZ",
        "Type anything on the keyboard as you normally would. Keys are ignored now; Esc still works.",
        "Klavyede her zamanki gibi bir şeyler yaz. Tuşlar şu an devre dışı; Esc çalışır.",
    ),
    "wave": Prompt(
        "WAVE TO SOMEONE",
        "BİRİNE EL SALLA",
        "Wave to someone beside the screen, as you naturally would.",
        "Ekranın yanındaki birine doğal şekilde el salla.",
    ),
    "touch_face": Prompt(
        "RUB EYES / GLASSES",
        "GÖZ OVUŞTUR / GÖZLÜK",
        "Rub your eyes or adjust your glasses.",
        "Gözlerini ovuştur ya da gözlüğünü düzelt.",
    ),
    "phone": Prompt(
        "LOOK AT YOUR PHONE",
        "TELEFONUNA BAK",
        "Pick up your phone and look at it, as you naturally would.",
        "Telefonunu eline al ve doğal şekilde ona bak.",
    ),
}


@dataclass(frozen=True)
class Timing:
    cue: float  # Seconds of prompt and countdown, hand down.
    active: float
    release: float

    @property
    def total(self) -> float:
        return self.cue + self.active + self.release


# A long cue (hands down, read what comes next) and a short active phase: a pose is formed
# and held well within 2 s, and the app votes 3 of 5 frames.
TIMINGS = {
    POSE: Timing(cue=4.0, active=3.5, release=1.0),
    SWIPE: Timing(cue=4.0, active=3.5, release=1.0),
    REST: Timing(cue=4.0, active=6.0, release=1.0),
    DISTRACTOR: Timing(cue=4.0, active=5.0, release=1.0),
    TWO_HANDS: Timing(cue=4.0, active=3.5, release=1.0),
}
# How long the review screen after each segment lasted when it continued by itself. It now
# waits for a key and is not recorded; only `script_seconds` estimates still take this.
REVIEW_SECONDS = 2.5


@dataclass(frozen=True)
class PlannedSegment:
    kind: str
    target: str
    repeat: int  # 1-based count of this (kind, target) in the script.

    @property
    def timing(self) -> Timing:
        return TIMINGS[self.kind]

    @property
    def prompt(self) -> Prompt:
        if self.kind == POSE:
            return POSE_PROMPTS[self.target]
        if self.kind == SWIPE:
            return SWIPE_PROMPTS[self.target]
        if self.kind == DISTRACTOR:
            return DISTRACTOR_PROMPTS[self.target]
        if self.kind == TWO_HANDS:
            return TWO_HANDS_PROMPT
        return REST_PROMPT

    @property
    def title(self) -> str:
        return self.prompt.title


def build_script(
    seed: int,
    pose_reps: int = 3,
    swipe_reps: int = 3,
    rests: int = 4,
    two_hands: int = 2,
) -> list[PlannedSegment]:
    """The take's segments in order; the same arguments always give the same script.

    Task segments come in rounds (each pose and swipe once per round, shuffled). The take
    opens with a rest, and the other rests, every distractor and the two-hand segments
    are spread evenly between the tasks. No target follows itself.
    """
    if min(pose_reps, swipe_reps, rests, two_hands) < 0 or rests < 1:
        raise ValueError("repetition counts must not be negative, and a take needs a rest")
    rng = random.Random(seed)
    tasks: list[PlannedSegment] = []
    for round_index in range(max(pose_reps, swipe_reps)):
        batch = [PlannedSegment(POSE, pose, round_index + 1) for pose in POSE_TARGETS if round_index < pose_reps]
        batch += [
            PlannedSegment(SWIPE, swipe, round_index + 1)
            for swipe in SWIPE_TARGETS
            if round_index < swipe_reps
        ]
        rng.shuffle(batch)
        tasks += batch
    tasks = _no_repeats(tasks)

    idle = [PlannedSegment(REST, REST_TARGET, index + 2) for index in range(rests - 1)]
    idle += [PlannedSegment(DISTRACTOR, name, 1) for name in DISTRACTOR_PROMPTS]
    rng.shuffle(idle)
    both = [PlannedSegment(TWO_HANDS, TWO_HANDS_TARGET, index + 1) for index in range(two_hands)]
    return [PlannedSegment(REST, REST_TARGET, 1), *_spread(_spread(tasks, idle), both)]


def script_seconds(script: Sequence[PlannedSegment], review_s: float = 0.0) -> float:
    """Planned length without pauses; pass `REVIEW_SECONDS` to count every review screen."""
    return sum(segment.timing.total + review_s for segment in script)


def _no_repeats(items: list[PlannedSegment]) -> list[PlannedSegment]:
    # Shuffled rounds can meet at a boundary with the same target; swap such an item away.
    items = list(items)
    for index in range(1, len(items)):
        if not _same_target(items[index], items[index - 1]):
            continue
        for other in range(len(items)):
            candidate = list(items)
            candidate[index], candidate[other] = candidate[other], candidate[index]
            if _repeats(candidate) < _repeats(items):
                items = candidate
                break
    return items


def _repeats(items: Sequence[PlannedSegment]) -> int:
    return sum(_same_target(a, b) for a, b in zip(items, items[1:]))


def _same_target(a: PlannedSegment, b: PlannedSegment) -> bool:
    return (a.kind, a.target) == (b.kind, b.target)


def _spread(base: list[PlannedSegment], extras: list[PlannedSegment]) -> list[PlannedSegment]:
    """Insert `extras` at evenly spaced positions, never first."""
    result = list(base)
    count = len(extras)
    # Positions refer to `base`; inserting from the back keeps earlier positions valid.
    positions = [round(len(base) * (index + 1) / (count + 1)) for index in range(count)]
    for position, extra in sorted(zip(positions, extras), key=lambda pair: -pair[0]):
        result.insert(max(position, 1), extra)
    return result
