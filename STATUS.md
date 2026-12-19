# Status: our own hand-joint model, benchmark and model selector

Branch [`feat/model-benchmark`](https://github.com/erdemylmaz/hand_gesture_control/tree/feat/model-benchmark) on Erdem's fork of
`BerkayYagizEren/hand_gesture_control`. A pull request to Berkay's repo follows once the pilot comparison is in.
Erdem's session keeps this file current; teammates post their own updates in [`status/`](status/README.md).

**Last update: 19 Dec 2026, 17:30 (Istanbul)**

## What you need to do now

| Who | Task | Time | How |
|---|---|---|---|
| Everyone | Label the hand joints of your part of the frames (part numbers below) | 15–20 min | [Joint labelling](#joint-labelling) |
| Everyone with an agent | Set up the branch and let your agent read `AGENTS.md` | 5 min | [Set up the branch](#set-up-the-branch) |
| Everyone | Post a short update in `status/<your-name>.md` when you finish something | 2 min | [`status/README.md`](status/README.md) |
| Berkay | Review the pull request when it opens (tomorrow) | | |

## Goal

The course project is to train our own hand-joint extractor and show it against the MediaPipe API the prototype uses,
on the same data and hardware. Plan and requirements: [`specs/model-benchmark.md`](specs/model-benchmark.md).

| Model | Output | Candidates (pilots) |
|---|---|---|
| Joint extractor (the main model) | hand box + 21 joints | YOLO26n-pose, YOLO26s-pose, YOLO11n-pose |
| Joint-to-gesture classifier | gesture from the 21 joints | small MLP (trained, see results) |
| Gesture detector (second approach) | hand box + gesture class, no joints | YOLO26n, YOLO26s, YOLO11n, YOLOv10n |
| Hand detector | hand box | YOLOv10n |

References, not trained by us: MediaPipe Hand Landmarker (the API we replace), the HaGRID authors' YOLOv10n hand and
gesture detectors.

## Where things stand

| Item | State |
|---|---|
| Spec | Done |
| App: model menu on the HUD (`b`, `v`, `c` keys), `--backend`, `--compare`, `--classifier learned`, MediaPipe fallback in mouse mode | Done, tested |
| App: our ONNX models run in the app; 2D pinch rule for our 2D joints | Done, tested; waits for our trained models |
| Data: 60,000-image HaGRIDv2 subset (512 px), official person-separated split, built on Colab | Done |
| Image benchmark on 6,000 HaGRID test images | MediaPipe and HaGRID authors' models done |
| Joint-to-gesture classifier | Trained, results below |
| Webcam clip: Erdem, normal light, 48 prompts, 14,339 frames | Recorded and benchmarked with MediaPipe |
| Pilot training of our 8 models on Colab (T4, one after another) | Running: run 1 of 8 (joints-yolo26n) at epoch 13/16; all 8 expected by about 05:00 on 20 Dec |
| Hand-labelled joints, 200 frames in 5 parts | Pack ready, waiting for labellers |
| Our models on the images, the clip and the labelled joints | After each pilot finishes |
| Best model chosen (Gantt 4D, 20 Dec) | 20 Dec, from the pilot comparison |
| Full training of the chosen model | After the team agrees on the choice |
| Pull request to Berkay's repo | 20 Dec |

## Results so far

Every number comes from a file in [`benchmarks/results/`](benchmarks/results). Report page with charts:
[`docs/report/index.html`](docs/report/index.html) (open it in a browser).

**Hand detection, HaGRID test part** (6,000 images, 8,309 hands, 2,059 people not seen in training; IoU 0.5):

| Model | Precision | Recall | F1 | Recall, small hands |
|---|---|---|---|---|
| MediaPipe (app threshold 0.5) | 0.961 | 0.865 | 0.910 | 0.667 |
| HaGRID authors' hand detector, YOLOv10n | 0.966 | 0.998 | 0.982 | 0.994 |

MediaPipe is precise but misses far-away hands. The authors' detector was trained on all of HaGRID, so it is a ceiling,
not a rival for our 16-epoch pilots.

**Joints to app poses** (on MediaPipe joints, test hands):

| Classifier | App poses right | Unmapped gestures that trigger an action |
|---|---|---|
| Hand-written rules (the app today) | 79.9% | 52.4% |
| Our learned classifier (MLP) | 93.6% | 5.9% |

**MediaPipe on Erdem's webcam clip** (normal light, 48 prompts):

| Hand found | Pose accuracy | Intended action fired | Unintended mouse actions while resting | Speed |
|---|---|---|---|---|
| 100% | 85.1% (FIST 49.6%, THUMBS_UP 47.7%) | 25 of 33 (76%) | 7 (2.3 per minute) | 5.0 ms per frame |

**Our first model during training** (joints-yolo26n, validation, epoch 13 of 16): hand box mAP50-95 0.80, joint
mAP50-95 0.51. Final numbers come when the run ends.

HaGRID's joint labels were made by MediaPipe, so on HaGRID our joints can only be scored as "agreement with MediaPipe".
The hand-labelled frames are what can show real joint accuracy.

## Joint labelling

200 frames from the webcam clip, split into 5 parts of 40. Each part is one web page with its frames built in: open it
in Chrome, Safari or Firefox, no install, no Python, works offline.

| Part | Labeller | State |
|---|---|---|
| 1 | Erdem | Open |
| 2 | Berkay | Open |
| 3 | Can | Open |
| 4 | Ömer | Open |
| 5 | Umut | Open |

1. Get `joint-labelling-pack.zip` (14 MB) from the Drive link Erdem shares (file `hand-gesture/joint-labelling-pack.zip`)
   and unzip it. It holds the 5 pages and a README in English and Turkish.
2. Open `label-part-<your part>-of-5.html`. Type your name.
3. Click the 21 joints in the order the page asks: wrist, then each finger from its base to its tip, thumb first. The
   hand diagram highlights the next joint.
   - `u` undo, `h` joint hidden, `s` skip a frame without a clear hand, `Enter` save and next, `b` previous frame.
   - Mouse wheel zooms at the cursor; drag with the right button or Shift to move; `z` shows the whole frame.
   - Blurred joints: click where they are. Mark `h` only when you cannot see the joint at all.
4. Your work is kept in the browser as you go, so you can close the page and come back on the same computer and browser.
5. When the page says the part is done, click **Download labels** and send the downloaded
   `labels-part-<n>-<name>.json` (a few KB) to Erdem.

The frames show Erdem's face: keep the pack inside the team. Erdem merges the returned files with
`.venv/bin/python -m benchmarks.tools.label_pack import <files>` and the joint comparison runs on them.

## Set up the branch

macOS with Python 3.12 (the app uses macOS input APIs; labelling only needs a browser).

```sh
git clone https://github.com/BerkayYagizEren/hand_gesture_control.git   # skip if you have it
cd hand_gesture_control
git remote add erdem https://github.com/erdemylmaz/hand_gesture_control.git
git fetch erdem
git switch -c feat/model-benchmark --track erdem/feat/model-benchmark
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-models.txt
.venv/bin/python -m pytest -q                        # about 1,330 tests, about 20 s
.venv/bin/python -m src.main --list-backends         # models the app can use
.venv/bin/python -m src.main --camera builtin        # the app on the MacBook camera
```

Our trained model files (`models/weights/*.onnx`) are not in git. They will be in the shared Drive folder
**hand-gesture / export** once the pilots finish; copy them into `models/weights/`.

Agents (Claude Code, Codex, Cursor): [`AGENTS.md`](AGENTS.md) has the rules and commands, and
[`docs/team/agent-prompt.md`](docs/team/agent-prompt.md) is a prompt to paste into a teammate's agent.

## Data and links

| What | Where |
|---|---|
| HaGRIDv2 (dataset, licence a CC BY-SA 4.0 variant) | https://github.com/hukenovs/hagrid |
| 512 px images (one 128 GB zip; we read only our 60k images from it, on Colab) | https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip |
| Annotations with joints (719 MB) | https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip |
| Our subset: list of the 60k images | [`training/manifests/subset-v1.json.gz`](training/manifests/subset-v1.json.gz) |
| Our subset: images and labels (3.8 GB tar) | Drive folder **hand-gesture** (Erdem shares on request) |
| Pilot results, checkpoints, exported models | Drive folder **hand-gesture** (`results/`, `runs/`, `export/`) |

Do not download the dataset onto a laptop: it is 128 GB, and everything we need is on Drive.

## What comes next

1. 20 Dec, through the night: the 8 pilots finish one by one; each is scored on the HaGRID test images, the webcam clip
   and the labelled joints as soon as it ends.
2. 20 Dec, morning: comparison table and a recommended model (accuracy, joints, false actions, frames per second on a
   MacBook); the team agrees on the model (Gantt 4D).
3. Full training of the chosen model (larger subset, more epochs; budget agreed first).
4. Pull request to Berkay's repo; Berkay reviews and merges.
5. Report and presentation: each work package owner writes their part from the result files.

## Decisions so far

- HaGRIDv2 at 512 px, a seeded 60,000-image subset balanced over the 34 classes, official split by person.
- Pilots first, with the same budget for every candidate; full training only after the comparison.
- Our joint model is 2D. The app's 3D-based rules run on a flat estimate, plus a 2D pinch rule.
- A gesture detector gives no joints, so mouse mode falls back to MediaPipe with it.
- MediaPipe stays the default model of the app. The new packages are optional (`requirements-models.txt`).
- Model weights, the dataset, webcam clips and labelling frames are never committed.
- One webcam take (normal light) is enough for now; dim and far takes are optional.
- Labelling parts are assigned one per team member (table above); swap freely, but update the table.

## Open points for the team

1. Ultralytics (used for training) is AGPL-3.0; the README says MIT and the repo has no licence file.
2. Where trained weights live long term (Drive for now).
3. Size and budget of the full training.

## Log

- 19 Dec, 17:30: first webcam clip recorded and benchmarked; MediaPipe image baseline and learned classifier done;
  labelling pack ready; first pilot at epoch 13/16.
- 19 Dec, 16:00: app model menu, ONNX backends, benchmarks and training code on the branch; pilots started on Colab.
- 19 Dec, afternoon: project audit, dataset located, spec written, Colab set up.
