# Agent guide: hand_gesture_control

For coding agents (Claude Code, Codex, Cursor) working on this repo for a team member. Read `STATUS.md` first: it says
what is done, what is running and what the team needs now.

## Project

CENG391 term project: a macOS app that controls the computer with hand gestures from the webcam. The prototype uses the
MediaPipe Hands API. The course goal is to train **our own hand-joint extractor** (hand box + 21 joints) on HaGRIDv2 and
compare it with MediaPipe. Spec: `specs/model-benchmark.md`.

## Branches and remotes

- Berkay's repo (`origin`, `BerkayYagizEren/hand_gesture_control`) is the main repo; Berkay merges into it.
- Model and benchmark work lives on `feat/model-benchmark` in Erdem's fork:
  `git remote add erdem https://github.com/erdemylmaz/hand_gesture_control.git && git fetch erdem`
  `git switch -c feat/model-benchmark --track erdem/feat/model-benchmark`
- Never push to `main`, never force-push. Changes go in a pull request: to `erdemylmaz/hand_gesture_control`
  branch `feat/model-benchmark` while that branch is open, to Berkay's repo otherwise.

## Setup and checks

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-models.txt
.venv/bin/python -m pytest -q          # the whole suite, about 20 s; must stay green
.venv/bin/python -m src.main --list-backends
```

Tests never open the camera or post real input events. Keep it that way: inject fakes.

## Where things are

| Path | What |
|---|---|
| `src/vision/backends/` | Model backends (MediaPipe, our ONNX joint and gesture models), manager, registry (`models/backends.json`) |
| `src/main.py`, `src/ui/` | App, HUD, model menu, compare view |
| `benchmarks/images/` | HaGRID test-image benchmark (runs on Colab) |
| `benchmarks/clips/` | Prompted webcam recorder and clip benchmark |
| `benchmarks/tools/label_pack.py` | Browser labelling pages for hand joints, and the import of returned labels |
| `benchmarks/results/` | Result JSON files: the only source for numbers in reports |
| `training/` | HaGRID subset builder, pilot runner and Colab scripts |
| `status/` | One update file per team member |

## Rules

- Never commit `records/` (webcam clips and labelling frames show faces), `models/weights/`, `models/dev/`, datasets or
  checkpoints. They are git-ignored; do not force-add them.
- Do not download HaGRID (128 GB) to a laptop. The subset, checkpoints and exported models are in Erdem's shared Drive
  folder `hand-gesture`.
- Do not start training runs or Colab sessions: training is coordinated by Erdem's session and has a budget.
- Numbers in reports and slides must come from `benchmarks/results/*.json`. HaGRID joints were produced by MediaPipe:
  call joint scores on HaGRID "agreement with MediaPipe", never accuracy.
- MediaPipe stays the app's default model; new dependencies go in `requirements-models.txt`, imported lazily.
- Joint labelling is done by a person in the browser page; an agent must never place or suggest joint positions.

## Status updates

Write or update `status/<your-name>.md` (template in `status/README.md`) and open a pull request with only that file
against `erdemylmaz/hand_gesture_control` branch `feat/model-benchmark`. One file per person, so updates never conflict.
