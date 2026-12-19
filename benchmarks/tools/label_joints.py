"""Hand-label hand joints on frames of the recorded clips, as ground truth that no model made.

    .venv/bin/python -m benchmarks.tools.label_joints --clips records/clips --n 200
    .venv/bin/python -m benchmarks.tools.label_joints --clips records/clips --n 200 --quick

The public dataset's joints were produced by MediaPipe, so they cannot judge MediaPipe.
These labels can, because nothing here runs or shows a model: no point is pre-filled,
not even a zoom box, since a suggested position pulls the human click toward that
model's answer.

Click the joint the panel names, in the order shown (the diagram highlights it). Drag a
box to zoom in on the hand; z shows the whole frame again, + and - zoom at the cursor.
u (or Backspace) undoes the last joint, o marks the asked joint as hidden, s skips a
frame without a clear hand, Enter saves once every joint is placed, b goes back one
frame, q quits. Every saved frame is on disk at once; run the same command to resume.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from benchmarks.clips.labels import Clip, find_clips
from benchmarks.clips.protocol import KINDS
from benchmarks.clips.record import window_visible
from benchmarks.clips.video import iter_frames
from benchmarks.tools.joint_labels import (
    JOINT_NAMES,
    DEFAULT_KINDS,
    JointClicks,
    LabelFile,
    Sample,
    ZoomView,
    make_header,
    plan_samples,
)

VIEW_SIZE = (960, 720)
PANEL_WIDTH = 320
DRAG_PIXELS = 6  # A press that moves further is a zoom box, not a click.
TITLE = "Joint labelling"
KEY_NONE = 255
# Bones between joints, for drawing (as in the HUD).
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)  # fmt: skip
# A right hand, palm to the camera, as the user sees it in the mirrored preview (thumb left).
DIAGRAM = (
    (130, 285), (95, 262), (68, 232), (48, 205), (32, 178),
    (92, 170), (86, 122), (82, 92), (79, 64),
    (124, 163), (124, 110), (124, 76), (124, 46),
    (155, 168), (159, 120), (162, 89), (165, 62),
    (182, 182), (190, 146), (195, 122), (199, 100),
)  # fmt: skip
WHITE, GREY, GREEN, YELLOW, RED = (235, 235, 235), (150, 150, 150), (80, 210, 80), (0, 220, 255), (70, 70, 230)


class FrameSession:
    """Labelling of one frame: mouse and key handling, and drawing. No OpenCV window here."""

    def __init__(
        self,
        image: np.ndarray,
        sample: Sample,
        joints: Sequence[int],
        position: int,
        total: int,
        view_size: tuple[int, int] = VIEW_SIZE,
    ) -> None:
        self.image = image
        self.sample = sample
        self.clicks = JointClicks(joints)
        self.view = ZoomView((image.shape[1], image.shape[0]), view_size)
        self.position = position
        self.total = total
        self.outcome: str | None = None  # "save", "skip", "back" or "quit".
        self.cursor: tuple[int, int] | None = None
        self._press: tuple[int, int] | None = None
        self._drag_to: tuple[int, int] | None = None
        self._started = time.monotonic()

    def mouse(self, event: int, x: int, y: int, flags: int = 0) -> None:
        view_w, view_h = self.view.view_size
        inside = 0 <= x < view_w and 0 <= y < view_h
        if event == cv2.EVENT_MOUSEMOVE:
            self.cursor = (x, y) if inside else None
            if self._press is not None:
                self._drag_to = (min(max(x, 0), view_w - 1), min(max(y, 0), view_h - 1))
        elif event == cv2.EVENT_LBUTTONDOWN and inside:
            self._press, self._drag_to = (x, y), None
        elif event == cv2.EVENT_LBUTTONUP and self._press is not None:
            press, drag = self._press, self._drag_to
            self._press = self._drag_to = None
            if drag is not None and max(abs(drag[0] - press[0]), abs(drag[1] - press[1])) > DRAG_PIXELS:
                self.view.zoom_to(*self.view.to_image(*press), *self.view.to_image(*drag))
            elif self.view.contains(*press):
                # The press, not the release: a hand drifts while the button comes up.
                self.clicks.place(*self.view.to_image(*press))

    def key(self, key: int) -> None:
        if key in (ord("u"), 8, 127):
            self.clicks.undo()
        elif key == ord("o"):
            self.clicks.occlude()
        elif key == ord("s"):
            self.outcome = "skip"
        elif key in (13, 10) and self.clicks.complete:
            self.outcome = "save"
        elif key == ord("z"):
            self.view.reset()
        elif key in (ord("+"), ord("="), ord("-")):
            center = self.view.to_image(*self.cursor) if self.cursor else self._rect_center()
            self.view.zoom(1.5 if key != ord("-") else 1 / 1.5, center)
        elif key == ord("b"):
            self.outcome = "back"
        elif key in (ord("q"), 27):
            self.outcome = "quit"

    def record(self, labeller: str | None) -> dict[str, object]:
        status = "labelled" if self.outcome == "save" else "skipped"
        height, width = self.image.shape[:2]
        return {
            "id": self.sample.id,
            "clip": self.sample.clip,
            "frame": self.sample.frame,
            "status": status,
            "joints": self.clicks.as_dict() if status == "labelled" else None,
            "width": width,
            "height": height,
            "labeller": labeller,
            "seconds": round(time.monotonic() - self._started, 1),
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def render(self) -> np.ndarray:
        view_w, view_h = self.view.view_size
        canvas = np.full((view_h, view_w + PANEL_WIDTH, 3), 30, np.uint8)
        canvas[:, :view_w] = self.view.render(self.image)
        placed = dict(zip(self.clicks.joints, self.clicks.values))
        points = {
            joint: tuple(round(v) for v in self.view.to_view(*value))
            for joint, value in placed.items()
            if value is not None
        }
        for a, b in CONNECTIONS:
            if a in points and b in points:
                cv2.line(canvas, points[a], points[b], GREY, 1, cv2.LINE_AA)
        for joint, point in points.items():
            cv2.circle(canvas, point, 4, GREEN, 1, cv2.LINE_AA)
            cv2.circle(canvas, point, 1, GREEN, -1)
        if self._press is not None and self._drag_to is not None:
            cv2.rectangle(canvas, self._press, self._drag_to, YELLOW, 1)
        if self.cursor is not None and not self.clicks.complete:
            x, y = self.cursor
            cv2.line(canvas, (x - 12, y), (x - 3, y), YELLOW, 1)
            cv2.line(canvas, (x + 3, y), (x + 12, y), YELLOW, 1)
            cv2.line(canvas, (x, y - 12), (x, y - 3), YELLOW, 1)
            cv2.line(canvas, (x, y + 3), (x, y + 12), YELLOW, 1)
        self._draw_panel(canvas, view_w)
        return canvas

    def _draw_panel(self, canvas: np.ndarray, left: int) -> None:
        def text(line: str, y: int, scale: float = 0.5, color: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
            cv2.putText(canvas, line, (left + 12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

        sample = self.sample
        text(f"Frame {self.position + 1} of {self.total}", 24)
        text(f"{sample.clip} #{sample.frame}", 46, 0.42, GREY)
        text(f"prompt {sample.target}, {sample.condition}", 66, 0.42, GREY)
        current = self.clicks.current
        if current is None:
            text("All joints placed.", 104, 0.6, GREEN, 2)
            text("Enter: save   u: undo", 128, 0.5, GREEN)
        else:
            text("Click:", 100, 0.5, GREY)
            text(JOINT_NAMES[current], 126, 0.62, YELLOW, 2)
            text(f"joint {len(self.clicks.values) + 1} of {len(self.clicks.joints)}", 148, 0.45, GREY)
        top = 160
        origin = (left + 30, top)
        status = placed_joints(self.clicks)
        for a, b in CONNECTIONS:
            cv2.line(canvas, _offset(DIAGRAM[a], origin), _offset(DIAGRAM[b], origin), GREY, 1, cv2.LINE_AA)
        for joint, point in enumerate(DIAGRAM):
            center = _offset(point, origin)
            if joint == current:
                cv2.circle(canvas, center, 9, YELLOW, 2, cv2.LINE_AA)
            elif joint in status:
                cv2.circle(canvas, center, 4, GREEN if status[joint] else RED, -1, cv2.LINE_AA)
            elif joint in self.clicks.joints:
                cv2.circle(canvas, center, 4, WHITE, 1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, center, 2, GREY, -1)
            cv2.putText(canvas, str(joint), (center[0] + 6, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, GREY, 1)
        text("right hand, palm to camera, mirrored", top + 312, 0.38, GREY)
        help_lines = (
            "drag: zoom box   z: whole frame",
            "+ / -: zoom at cursor",
            "u: undo   o: joint hidden",
            "s: skip frame (no clear hand)",
            "b: back one frame   q: quit",
            "Click where the joint is, even if",
            "blurred; o only if you cannot see it.",
        )
        for row, line in enumerate(help_lines):
            text(line, top + 340 + row * 20, 0.42, GREY)

    def _rect_center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.view.rect
        return (x0 + x1) / 2, (y0 + y1) / 2


def placed_joints(clicks: JointClicks) -> dict[int, bool]:
    """Joint -> True if placed, False if marked hidden."""
    return {joint: value is not None for joint, value in zip(clicks.joints, clicks.values)}


def _offset(point: tuple[int, int], origin: tuple[int, int]) -> tuple[int, int]:
    return point[0] + origin[0], point[1] + origin[1]


class LabelWindow:
    def run(self, session: FrameSession) -> str:
        cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(TITLE, lambda event, x, y, flags, _param: session.mouse(event, x, y, flags))
        while session.outcome is None:
            cv2.imshow(TITLE, session.render())
            key = cv2.waitKey(15) & 0xFF
            if not window_visible(TITLE):
                return "quit"
            if key != KEY_NONE:
                session.key(key)
        return session.outcome

    def close(self) -> None:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def load_images(samples: Sequence[Sample], clips: dict[str, Clip]) -> dict[str, np.ndarray]:
    """Decode every sampled frame, reading each clip once from its start."""
    images: dict[str, np.ndarray] = {}
    by_clip: dict[str, dict[int, str]] = {}
    for sample in samples:
        by_clip.setdefault(sample.clip, {})[sample.frame] = sample.id
    for clip_id, wanted in sorted(by_clip.items()):
        if clip_id not in clips:
            raise FileNotFoundError(f"clip {clip_id} is not in the clips folder")
        for index, image in enumerate(iter_frames(clips[clip_id], stop=max(wanted) + 1)):
            if index in wanted:
                images[wanted[index]] = image
    return images


def label_all(file: LabelFile, images: dict[str, np.ndarray], labeller: str | None, window: LabelWindow) -> None:
    samples = file.samples
    joints = file.joints
    position = next((i for i, sample in enumerate(samples) if sample.id not in file.records), len(samples))
    revisit: set[str] = set()
    while position < len(samples):
        sample = samples[position]
        if sample.id in file.records and sample.id not in revisit:
            position += 1
            continue
        session = FrameSession(images[sample.id], sample, joints, position, len(samples))
        outcome = window.run(session)
        if outcome == "quit":
            return
        if outcome == "back":
            position = max(position - 1, 0)
            revisit.add(samples[position].id)
            continue
        file.append(session.record(labeller))
        revisit.discard(sample.id)
        position += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchmarks.tools.label_joints", description=__doc__.split("\n\n")[0])
    parser.add_argument("--clips", type=Path, default=Path("records/clips"))
    parser.add_argument("--n", type=int, default=200, help="frames to label (default 200)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="wrist and five fingertips only")
    parser.add_argument("--kind", action="append", choices=KINDS, help="segment kinds to sample (default pose)")
    parser.add_argument("--out", type=Path, help="label file (default records/joint_labels/labels-<mode>.jsonl)")
    parser.add_argument("--labeller", help="who labels, as an id stored with each frame")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = "quick" if args.quick else "full"
    kinds = sorted(args.kind or DEFAULT_KINDS)
    out = args.out or Path("records/joint_labels") / f"labels-{mode}.jsonl"
    if out.exists():
        file = LabelFile.load(out)
        planned = {key: file.header.get(key) for key in ("mode", "seed", "n", "kinds")}
        asked = {"mode": mode, "seed": args.seed, "n": args.n, "kinds": kinds}
        if planned != asked:
            print(f"{out} was planned with {planned}; this run asks for {asked}. Use --out for a new file.", file=sys.stderr)
            return 2
    else:
        clips = find_clips(args.clips)
        samples = plan_samples(clips, args.n, args.seed, kinds)
        if not samples:
            print(f"no frames to label in {args.clips}", file=sys.stderr)
            return 1
        file = LabelFile.create(out, make_header(samples, mode, args.seed, args.n, kinds, str(args.clips)))
    pending = file.pending()
    print(f"{out}: {len(file.samples) - len(pending)} of {len(file.samples)} frames done")
    if not pending:
        return 0
    clips_by_id = {clip.clip_id: clip for clip in find_clips(args.clips)}
    print("decoding the sampled frames ...")
    images = load_images(file.samples, clips_by_id)
    window = LabelWindow()
    try:
        label_all(file, images, args.labeller, window)
    finally:
        window.close()
    labelled = sum(record["status"] == "labelled" for record in file.records.values())
    print(f"{labelled} labelled, {len(file.records) - labelled} skipped, {len(file.pending())} left, in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
