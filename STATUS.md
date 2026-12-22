# Status: our own hand-joint model, benchmark and model selector

Branch [`feat/model-benchmark`](https://github.com/erdemylmaz/hand_gesture_control/tree/feat/model-benchmark) on Erdem's fork of
`BerkayYagizEren/hand_gesture_control`. A pull request to Berkay's repo follows now that the pilot comparison is in.
Erdem's session keeps this file current; teammates post their own updates in [`status/`](status/README.md).

**Last update: 22 Dec 2026, 15:00 (Istanbul)**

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
| Image benchmark on 6,000 HaGRID test images | MediaPipe and HaGRID authors' models done; our pilots scored with Ultralytics mAP on the same test part |
| Joint-to-gesture classifier | Trained, results below |
| Webcam clip: Erdem, normal light, 48 prompts, 14,339 frames | Recorded; benchmarked with MediaPipe and our models |
| Pilot training of our 8 models on Colab (T4, one after another) | Done: all 8 finished, the last at 04:24 on 20 Dec |
| Benchmarks of the pilots: HaGRID test, MacBook (M5) speed, webcam clip with rules and learned classifier | Done, results below (hand box pilot: HaGRID test only) |
| Hand-labelled joints, 200 frames in 5 parts | Pack ready, waiting for labellers |
| Our models on the labelled joints | After the labels come back |
| Best model chosen (Gantt 4D, 20 Dec) | Done: joints-yolo26n (Erdem, 20 Dec) |
| Full training of YOLO26n and YOLO26s on the whole HaGRIDv2 train split (821,458 images) | YOLO26n done 21 Dec (12 epochs, 14.8 h, results below); YOLO26s training since 22 Dec 13:15, 9 epochs, until about 23 Dec 07:00 |
| Pull request to Berkay's repo | 20 Dec |

## Results so far

Every number comes from a file in [`benchmarks/results/`](benchmarks/results) or
[`training/results/pilots/`](training/results/pilots). Report page with charts:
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
| 100% | 85.1% (FIST 49.6%, THUMBS_UP 47.7%) | 25 of 33 (76%) | 7 (2.3 per minute) | 7.9 ms per frame (speed run on the MacBook) |

## Full training results

YOLO26n, trained on all 821,458 HaGRIDv2 train images for 12 epochs (warm start from its pilot, 14.8 h on a Colab L4).
Files: `training/results/pilots/joints-yolo26n-full.json`, `benchmarks/results/*joints-yolo26n-full*`. Model: Drive
`hand-gesture/export/joints-yolo26n-full.onnx`; in the app's model menu as "YOLO26n joints, full".

| Model | Joint mAP50-95 (HaGRID test) | Box mAP50-95 | Mac speed | Clip: hand found | Clip: poses right | Clip: actions hit | Middle pinch |
|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | 126 fps | 100% | 85.1% | 25 of 33 | 3 of 3 |
| **YOLO26n, full** | **0.622** | 0.843 | 53 fps | 99.9% | 83.8% | 25 of 33 | 1 of 3 |
| YOLO26n, pilot | 0.517 | 0.815 | 45 fps | 94.0% | 57.3% | 25 of 33 | 0 of 3 |
| YOLO26s, pilot | 0.587 | 0.833 | 31 fps | 99.0% | 74.0% | 26 of 33 | 1 of 3 |

Clip numbers use the app's rule classifier. With the learned classifier the full model gets 70.0% of poses right, so
the rules stay the better choice for our joints. The full model now nearly matches MediaPipe on poses and finds the
hand as often.

Wrong clicks fixed (22 Dec): the full model first fired 30 wrong mouse actions during tasks (MediaPipe 9) and 8
unwanted clicks at rest (MediaPipe 7), almost all left clicks from brief false pinches. On those frames the model is
unsure where the thumb or index tip is (keypoint confidence mostly below 0.99; on real pinches it is 0.997 or more),
while the pinch distance does not separate them. A pinch is now called only when both fingertips are at 0.99 or
above (`min_tip_confidence` in `models/backends.json`, on for this model only). The limit was chosen on the clip's
first repeat only; on repeats 2 and 3 it kept 189 of 193 real pinch frames and 2 of 137 false ones. Result on the
clip: 4 wrong mouse actions during tasks, 0 unwanted clicks at rest, every pinch still hit, poses right unchanged.
Middle pinch is 1 of 3: the second "hit" before the fix fired 3.3 s before GO, during the countdown. Joint scores on HaGRID are agreement with MediaPipe; the hand-labelled frames will give the
real joint accuracy.

YOLO26s gets 9 epochs instead of the planned 12. Its GPU machine sat idle for about 14 hours on the night of 21 Dec
(the dataset copy hung on a lost connection and nothing noticed) and used about 40 units. The 9 epochs are what the
remaining units allow above the 44.5-unit floor, with one session loss kept in reserve. Its last three epochs gave
YOLO26n only +0.009 joint mAP50-95 (0.612 after epoch 9, 0.621 after epoch 12, validation split), so the gap should
be small, but the two full runs are not trained for the same number of epochs.

## Pilot results

Eight pilots, same settings for each: 48,000 training images, 16 epochs, 512 px, one T4 on Colab. Accuracy is on the
6,000 HaGRID test images (Ultralytics mAP). Speed is the MacBook (Apple M5, CPU, 640×480 frames, mean of 300 frames).
The clip is Erdem's webcam take (normal light, 48 prompts, 14,339 frames). MediaPipe is the reference row.

**Joint models** (hand box + 21 joints). Clip columns: rules / learned classifier.

| Model | Box mAP50-95 | Joint mAP50-95 | Training | Mac speed | Clip: hand found (pose frames) | Clip: poses right | Clip: actions hit | Clip: unwanted mouse actions at rest | Clip: middle pinch hit |
|---|---|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | – | 7.9 ms, 126 fps | 100.0% (100.0%) | 85.1% / 84.1% | 25 / 26 of 33 | 7 / 7 | 3 of 3 |
| YOLO26n-pose | 0.815 | 0.517 | 1.9 h | 22.2 ms, 45 fps | 94.0% (91.2%) | 57.3% / 57.8% | 25 / 21 of 33 | 4 / 4 | 0 of 3 |
| YOLO26s-pose | 0.833 | 0.587 | 2.9 h | 32.6 ms, 31 fps | 99.0% (98.5%) | 74.0% / 58.0% | 26 / 21 of 33 | 8 / 8 | 1 of 3 |
| YOLO11n-pose | 0.834 | 0.447 | 1.1 h | 10.9 ms, 91 fps | 100.0% (100.0%) | 55.0% / 34.9% | 24 / 22 of 33 | 18 / 17 | 2 of 3 |

**Gesture and hand detectors** (box + gesture class, no joints; the app uses them in media mode only, so the clip has 18
action prompts for them). For MediaPipe the clip columns count the same 18 media prompts.

| Model | Box mAP50 | Box mAP50-95 | Training | Mac speed | Clip: hand found | Clip: poses right | Clip: actions hit | Clip: unwanted media actions at rest |
|---|---|---|---|---|---|---|---|---|
| MediaPipe (reference) | – | – | – | 7.9 ms, 126 fps | 100.0% | 85.1% | 11 of 18 | 0 |
| HaGRID authors' gesture detector, YOLOv10n (reference) | – | – | – | 22.6 ms, 44 fps | 100.0% | 74.8% | 12 of 18 | 6 |
| YOLO26n | 0.995 | 0.849 | 1.2 h | 12.9 ms, 78 fps | 95.6% | 71.9% | 11 of 18 | 0 |
| YOLO26s | 0.998 | 0.864 | 2.0 h | 23.8 ms, 42 fps | 93.2% | 72.5% | 13 of 18 | 0 |
| YOLO11n | 0.995 | 0.849 | 0.9 h | 47.0 ms, 21 fps | 99.4% | 83.1% | 12 of 18 | 1 |
| YOLOv10n | 0.997 | 0.849 | 1.3 h | 18.0 ms, 55 fps | 96.8% | 82.3% | 12 of 18 | 0 |
| YOLOv10n hand box (no gesture class) | 0.990 | 0.844 | 1.2 h | – | – | – | – | – |

"–": not measured. MediaPipe and the authors' model were not trained by us and have no score on this mAP. The hand box
pilot has no speed or clip run. The clip runs also log their own timings, but they vary too much between runs of the
same model (joints-yolo26n: 5.5 fps with rules, 30.7 fps with the learned classifier), so speed comes from the separate
speed run. Unwanted media actions at rest for the joint models: 0 for MediaPipe and YOLO26n, 2 for YOLO26s, 1 for
YOLO11n (rules).

What we found:

- YOLO26n-pose and YOLO26s-pose both get a full run. YOLO26n runs in real time on the MacBook (45 fps) and has the fewest unwanted
  mouse actions at rest (4, MediaPipe 7). YOLO26s-pose has the best joints (0.587) but is slower (31 fps) and took 1.5
  times as long to train. YOLO11n-pose is faster, but its joints are weaker (0.447) and it fired 18 unwanted mouse
  actions at rest.
- Our joint models still trail MediaPipe on the clip. YOLO26n found the hand on 91.2% of pose frames (MediaPipe 100%)
  and got the poses right 57.3% of the time (MediaPipe 85.1%).
- No joint model handles the middle pinch yet: YOLO26n hit it 0 of 3 times, MediaPipe 3 of 3.
- The learned classifier does not help our joints yet (it was trained on MediaPipe's joints).
- These are pilots: 16 epochs on 48,000 images. The full run trains on the whole train split, starting from the pilot.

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

Our trained model files (`models/weights/*.onnx`) are not in git. They are in the Drive folder
**hand-gesture / export** (shared by Erdem); copy them into `models/weights/`.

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

1. Full training on the whole HaGRIDv2 train split (821,458 images), one after the other (Colab allows one GPU
   session): YOLO26n done (12 epochs); YOLO26s running, 9 epochs, until about 23 Dec 07:00.
2. When it ends: score it on the HaGRID test images, the MacBook speed run and the webcam clip, as for the pilots, and
   put the model in the Drive folder **hand-gesture / export**.
3. Labelled joints back from the team; compare MediaPipe and our models on them.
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
- Both YOLO26n-pose and YOLO26s-pose are trained fully; the app's model menu will offer both (Erdem, 20 Dec).
  YOLO26n is the fast option, YOLO26s the more accurate one.
- The full run uses the whole HaGRIDv2 train split and starts from the pilot's weights (warm start).
- Budget for both full runs: 150 Colab units, split so both get 12 epochs (about 51 and 84 units).
- YOLO26s: 9 epochs (58 units) after the idle night cost about 40 units; the 44.5-unit floor stays (22 Dec).

## Open points for the team

1. Ultralytics (used for training) is AGPL-3.0; the README says MIT and the repo has no licence file.
2. Where trained weights live long term (Drive for now).

## Log

- 22 Dec, 15:00: wrong clicks of the full YOLO26n model fixed: a pinch needs confident fingertips (30 wrong mouse
  actions during tasks to 4, 8 unwanted clicks at rest to 0).
- 22 Dec, 13:15: YOLO26s full training started (9 epochs). Its first GPU machine sat idle overnight because the
  dataset copy hung; about 40 units lost. The copy now runs in the background on the machine.
- 21 Dec: YOLO26n full run finished (joint mAP50-95 0.622, 83.8% poses right on the clip).
- 20 Dec, 23:37: full dataset on Drive (34 shards, 98 GB); YOLO26n full training started on an L4, YOLO26s next.
- 20 Dec, 21:45: pilot results added here and on the report page; full training of joints-yolo26n started (whole train
  split, warm start from the pilot, up to 90 units; decided by Erdem).
- 20 Dec, 20:23: speed of MediaPipe and the 8 ONNX models measured on the MacBook (M5).
- 20 Dec: webcam clip benchmarked with the 7 joint and gesture pilots and the authors' gesture detector (rules), and
  with MediaPipe and the 3 joint models using the learned classifier.
- 20 Dec, 04:24: the last of the 8 pilots finished; all ran 16 epochs.
- 19 Dec, 17:30: first webcam clip recorded and benchmarked; MediaPipe image baseline and learned classifier done;
  labelling pack ready; first pilot at epoch 13/16.
- 19 Dec, 16:00: app model menu, ONNX backends, benchmarks and training code on the branch; pilots started on Colab.
- 19 Dec, afternoon: project audit, dataset located, spec written, Colab set up.
