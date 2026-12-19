# Benchmarks: recorded webcam clips, speed and hand-labelled joints

These tools compare the team's hand models with MediaPipe on the same labelled webcam clips
and the same machine. The image benchmark in `benchmarks/images/` is documented separately.

| Command | What it does | Output |
|---|---|---|
| `python -m benchmarks.clips.record` | Films a prompted take: a video plus a label file | `records/clips/<clip>.mp4` and `.jsonl` |
| `python -m benchmarks.clips.run` | Runs backends and the real app pipeline over the clips | `benchmarks/results/clips__<variant>__<clip>.json` |
| `python -m benchmarks.clips.report` | Prints the Markdown tables from those files | stdout |
| `python -m benchmarks.speed` | Measures latency, FPS and cold start | `benchmarks/results/speed__<backend>__<machine>.json` |
| `python -m benchmarks.tools.label_joints` | Lets a person click hand joints on sampled frames | `records/joint_labels/labels-<mode>.jsonl` |
| `python -m benchmarks.joints_eval` | Compares backends' joints with those labels | `benchmarks/results/joints__<backend>__<labels>.json` |

Run every command from the repository root with `.venv/bin/python`.

**The clips show faces.** They stay in `records/`, which git ignores. Never commit or upload
them. The result files hold only numbers, ids and hashes.

## 1. Filming session

Plan on three takes. The default script, `clips-v2`, is 7.1 minutes of prompts; after each
of its 48 segments a review screen waits until you press a key, so a take lasts 7.1 minutes
plus the time you spend reviewing. Use one
subject, the same camera, and the camera position the app is normally used from.

```sh
# Check the script without the camera:
.venv/bin/python -m benchmarks.clips.record --condition normal --dry-run

# 1. Normal light: room lights on, face lit from the front, about 50-70 cm from the camera.
.venv/bin/python -m benchmarks.clips.record --condition normal --subject s01 --seed 1

# 2. Dim light: main light off, a lamp or the screen only; the hand must still be visible to you.
.venv/bin/python -m benchmarks.clips.record --condition dim --subject s01 --seed 2

# 3. Far: same light as take 1, sitting or standing about 1.5-2 m from the camera.
.venv/bin/python -m benchmarks.clips.record --condition far --subject s01 --seed 3
```

Each seed gives a different order of the same prompts, so no model benefits from one fixed
order. Use `--hand left` if the gestures are made with the left hand. More subjects use
`--subject s02` and so on. Any other condition name works too, for example
`--condition backlit`.

**What the script asks for.** Each prompt has three phases, then a review screen:

- **cue** (4 s, the "get ready" screen): what comes next and how to do it, in English and
  Turkish (NEXT / SIRADAKİ), with a countdown. Keep your hands down until GO.
- **GO**: perform the gesture;
- **release** (1 s): drop the hand;
- **review** (no time limit): a replay of what was just recorded loops in the preview until
  you keep the segment (space or Enter), retry it, go back or skip it. Nothing is recorded
  while it is on screen, so the next segment's cue directly follows this segment in the
  video. (Takes filmed before the review waited for a key have its frames as void lines with
  reason `review`; no metric counts them.)

Rest and distractor segments and the review screen also show the next prompt as a hint.

| Kind | Targets | Repeats (default) | Cue / active / release, s |
|---|---|---|---|
| pose | POINTING, PINCH, MIDDLE_PINCH, FIST, TWO_FINGER, OPEN_PALM, THUMBS_UP, THREE_FINGER | 3 each | 4.0 / 3.5 / 1.0 |
| swipe | LEFT, RIGHT, UP, DOWN: open palm, still about half a second, one quick sweep, hand down | 3 each | 4.0 / 3.5 / 1.0 |
| rest | hands out of view | 4 | 4.0 / 6.0 / 1.0 |
| distractor | scratch head, drink, type, wave, touch face, phone | one each | 4.0 / 5.0 / 1.0 |
| two hands | both open palms | 2 | 4.0 / 3.5 / 1.0 |

48 segments: 427 s (7.1 minutes) of prompts, plus the time you spend on the 48 review
screens. `--pose-reps 2 --swipe-reps 2` gives a shorter take. The same prompt never runs
twice in a row. Rests, distractors and two-hand segments are spread evenly through the take.

**Keys while filming** (the window shows them in English and Turkish; Caps Lock does not matter):

| Key | On the review screen | During a segment |
|---|---|---|
| `r` | retry this segment (Tekrar) | restart it |
| `b` | go back: redo the previous segment, then this one (Geri) | the same |
| `s` | skip it: left out of the labels (Atla) | skip it now |
| space or Enter | keep it and start the next one (Sakla, devam et) | space pauses |
| `p` | pause; the review shows again on resume | pause; the segment restarts on resume |
| `q` or `Esc`, twice | discard the whole take | the same |

During the "type on the keyboard" distractor (and the first second of its review) every key
but `Esc` is ignored, so typing cannot pause, skip or discard anything. Closing the window
discards the take. Frames of a paused, retried, skipped or redone attempt stay in the video
but are marked void, and no metric uses them. A skipped segment leaves a gap in the segment
indices and is listed in the footer (`skipped_segments`); the runner and metrics score the
segments that remain.

**Safety checks:**

- The recorder refuses to start with less than 2 GB free.
- It stops and discards the take if free space falls below 1 GB while filming.
- It never overwrites an existing clip.
- Before saving, it decodes the video again and checks that the frame count equals the
  number of recorded timestamps.
- It prints the size written, and a note if the take is above 8 MB per minute (the 40 MB
  per 5-minute budget). Files are written as `.partial` and renamed at the end; partials
  older than 10 minutes are removed on the next start.

**Clip format:**

- **Video**: H.264 in MP4 (`avc1` through OpenCV's FFmpeg; x264 at its default CRF 23,
  which OpenCV does not let us change).
- **Size**: about 2.6 MB per minute (13.2 MB for 5 minutes), measured at 640x480 on a
  4-second camera test of a still room at about 24 fps. That is a figure for a still scene,
  not a guarantee: H.264 at a fixed CRF has no size cap, and a moving person or sensor noise
  in dim light makes the file larger. The recorder prints the real figure. A take above the
  budget is still valid; check free space before the next one, or film shorter takes
  (`--pose-reps 2 --swipe-reps 2`).
- **Orientation**: frames are stored mirrored, exactly as `CameraStream(mirror=True)`
  hands them to the live app's detector, and the header says `"mirrored": true`. Every
  consumer decodes them with `benchmarks.clips.video.iter_frames`, which flips a clip only
  if it was not stored mirrored. Every model therefore sees the orientation the app gives it.
- **Labels** (`<clip>.jsonl`):
  - a header: protocol version, condition, subject, seed, hand, camera size, nominal fps,
    codec and the script;
  - one line per frame, with the frame's capture timestamp (the app's monotonic clock, in
    seconds);
  - one line per segment: kind, target, repeat, and the frames `cue_frame`, `start_frame`
    (GO), `end_frame` (end of active) and `span_end_frame` (end of release);
  - void lines for discarded attempts;
  - a footer.

## 2. Clip benchmark

```sh
.venv/bin/python -m benchmarks.clips.run --clips records/clips --backend mediapipe [--backend NAME ...]
.venv/bin/python -m benchmarks.clips.run --clips records/clips --backend joints-yolo26n --classifier learned
.venv/bin/python -m benchmarks.clips.report --confusion mediapipe   # tables again, from the saved files
```

Backends come from the app's registry (`models/backends.json`). A backend whose model file
is missing is refused. `--classifier learned` classifies joints with the trained pose
classifier instead of the rules. Its results are filed under the variant
`<backend>+learned`, so they get their own rows and never pool with the rule results.

**How a clip is run.** For each clip and backend:

1. The frames are decoded in order. A fresh backend gets each frame with
   `timestamp_ms = int(capture_time * 1000)`, which is the value the live app passes, and
   the run fails if the backend returns a different timestamp. Tracking models therefore
   see the sequence the app would give them. Inference runs once per clip.
2. The cached detections drive the real `GestureControlApp` headless:
   - **mouse pass**: `MockMouseController`. It sees the pinches, scroll, clutch and the
     three-finger mode switch.
   - **media pass**: `MockMediaController`. It sees swipes and thumbs-up play/pause.
   Both passes use a swap controller that refuses to post OS events. No SWAP-mode pass is
   run, because the app's `SwapController` runs AppleScript even when `post_event` is
   mocked.

   A gesture detector (`gestures-*`, boxes with a class and no joints) gets the media pass
   only. In MOUSE mode the live app sends its frames to the MediaPipe fallback, because the
   cursor needs joints, so a mouse pass would measure something the app never does. Its
   mouse-pass columns read n/a, and its prompts scored in the mouse pass (PINCH,
   MIDDLE_PINCH, TWO_FINGER, FIST, THREE_FINGER) count as neither hits nor misses. Its poses
   come from the box labels through the app's HaGRID map (`src/vision/gesture_map.py`, marked
   provisional there).
3. A three-finger mode switch is recorded as a `mode_switch` event. The pass then sets its
   mode back at once, so it never leaves MOUSE or MEDIA.
4. Tick time is the capture time, as in the live app. The app's own constants apply
   unchanged: hand-loss timeout 0.2 s, voting window 5 with 3 votes, pose cooldown 1 s,
   mode-switch hold 0.5 s, and the swipe thresholds.

### Metric definitions

**Time spans.** Each segment's span runs from its cue frame to its `span_end_frame`. The
spans partition the take except for void frames (paused or redone attempts), which no metric
counts.

**Scored frames** of a segment are the active-phase frames (GO to `end_frame`) at least
`settle` seconds after GO. The default settle is 0.8 s (`--settle`): about 0.3 s to react
to GO, 0.4 s to raise and form the hand, and the app's 3-of-5 vote (0.1 s at 30 fps). A
2.0 s pose therefore has 1.2 s scored. Counts use only scored frames unless stated otherwise.

**Pooling.** Every result stores numerators and denominators. Pooling over clips,
conditions or "all" sums them and then divides. Means of per-clip ratios are never used. A
ratio with a zero denominator is `null` (n/a), never 0.

| Metric | Definition |
|---|---|
| Hand found rate | Scored frames of pose, swipe and two-hand segments where the backend returned a hand the app can act on, divided by all those scored frames. A hand is a hand with joints, or for a gesture detector a box with finite coordinates (the app's own rule in `pose_source.observe`). Also in the JSON per kind (`hand_found_rate_by_kind`), and for two-hand segments as the share of frames with two hands (`two_hands_rate`). |
| Dropouts | Ticks, inside those scored frames, on which the app's hand-loss rule fires: the first tick at least 0.2 s (`HAND_LOSS_TIMEOUT`) after the last frame with a hand. That is the moment the app resets its gesture state. Per minute = dropouts / minutes of those scored frames (each frame lasts until the next frame's timestamp). |
| Rest false-hand rate | Scored rest frames where a hand was returned, divided by scored rest frames. |
| Pose accuracy | Over scored frames of pose segments: frames where the app's voted pose (`snapshot().pose` in the media pass) equals the prompt, divided by those frames. The media pass is used for every backend because it is the one mode every backend drives itself live; every mode votes the same way (5 frames, 3 votes, reset after 0.2 s without a hand). A frame where the backend found no hand counts as NO_HAND, so it is wrong. Frames within 3 ticks after a mode-switch undo are left out (`masked`), because the vote restarts there. |
| Pose accuracy given hand | The same numerator divided by the scored pose frames where a hand was found. It separates classification errors from detection errors. |
| Per-pose accuracy, confusion | Per prompted pose: frames by predicted pose (including NO_HAND). Rows are prompts, columns are predictions, and the diagonal divided by the row total is the per-pose accuracy. |
| Action hit | A prompt with an intended event (table below) is a hit if that event fires at least once in its span, in the pass that observes it. Hit rate = hit segments / prompted segments. Every further firing in the same span counts as an "extra fire". |
| Time to action | For a hit: time of the first intended firing minus the GO time. It includes the person's reaction and movement, so it measures the whole interaction, not the model. It can be negative if the person acted during the countdown. Reported as a median. |
| Unintended activations, idle | Activation events (table below) that fire in rest or distractor spans. Counted per pass (mouse, media), and per minute of rest and distractor span time. |
| Wrong actions in tasks | Activation events in pose, swipe or two-hand spans that are not the prompt's intended event, per pass, and per minute of those spans. Example: a left click while THUMBS_UP was prompted. A held THREE_FINGER switches modes once (the app latches it until the pose is released), so extra mode switches are the app's own. |
| Unscored | Activations during void frames: reported but in no rate. |
| Inference latency | Wall time of each `backend.detect` call, with the first 10 frames of each clip left out (warm-up). Reported as p50, p95, p99, mean and max, using linear interpolation between samples. FPS = 1000 / mean ms. Pooled percentiles come from 0.1 ms histograms, so they are within 0.05 ms of the exact value. |
| Tick time | Inference time plus the app's `process` time for the same frame, per pass. It excludes camera capture, decoding and HUD drawing. |

**Intended events and activations:**

| Prompt | Intended event | Pass |
|---|---|---|
| pose PINCH | `left_press` (mouse button down) | mouse |
| pose MIDDLE_PINCH | `right_press` | mouse |
| pose TWO_FINGER | `scroll` (enters scroll state) | mouse |
| pose FIST | `clutch` (enters clutch state) | mouse |
| pose THREE_FINGER | `mode_switch` | mouse |
| pose THUMBS_UP | `play_pause` | media |
| pose OPEN_PALM | `swipe_armed` (swipe detector armed) | media |
| swipe RIGHT, LEFT, UP, DOWN | `next_track`, `prev_track`, `volume_up`, `volume_down` | media |
| pose POINTING | none (it moves the cursor) | |

**Activations** are events with an effect outside the app's own state:

- `left_press`, `right_press`, `scroll`, `mode_switch`;
- `play_pause`, `next_track`, `prev_track`, `volume_up`, `volume_down`.

`clutch` and `swipe_armed` are internal states. They are scored as intended outcomes but
never as unintended activations. A `mode_switch` seen in the media pass during a
THREE_FINGER prompt is neither a hit nor an error, because that prompt is scored in the
mouse pass.

### Result file `clips__<variant>__<clip>.json`

The file is written with sorted keys. Everything except `timing` is deterministic for the
same clip, backend and code.

- `meta`:
  - backend name, label, kind and model hash; the variant and the classifier (`rules`,
    `learned`, or `box_label` for a gesture detector);
  - clip id, condition, subject, seed and hand;
  - frames, duration and measured fps;
  - hashes of the label file and the video;
  - the commit of the code and whether `src/` or `benchmarks/` had uncommitted changes;
  - the parameters (settle, warm-up, mask, hand-loss timeout, the passes run, and the pass
    the pose comes from).
- `counts`: every numerator and denominator above, including the confusion table, the
  per-action hits and latencies, and the unintended events by pass, by event and by segment.
- `summary`: the rates derived from `counts`.
- `segments`: per segment: scored frames, frames with a hand, the intended event, hit,
  latency, and the unintended events by pass.
- `timing`:
  - machine description, backend load time;
  - inference, app and tick statistics, with their 0.1 ms histograms for pooling.

  These are wall-clock times and change between runs.

### Caveats for the report

- **Ground truth is the prompt**, not a judgement of each frame. A slow or wrong human
  response counts against every backend equally. The settle margin and the release phase
  limit this but do not remove it.
- **Models see H.264-decoded frames**, not raw camera frames. Compression artefacts are the
  same for every backend.
- **Every frame is fed.** The live app drops frames when a model is slower than the camera,
  so a slow model does worse live than here. Accuracy is therefore optimistic for slow
  models. Compare the latency columns before reading accuracy.
- **Time to action includes the human.** Compare it between backends on the same clips, not
  as an absolute number.
- **Tick time excludes capture and the HUD.** It is the model plus the app logic only.
- **One subject and one camera** unless more are filmed. State the number of clips, subjects
  and minutes with every table.

## 3. Speed

```sh
.venv/bin/python -m benchmarks.speed --backend mediapipe [--backend NAME ...] [--size 640x480 --size 1280x720]
```

**Frames.**

- When `records/clips` holds clips, frames are taken from them in contiguous runs of 30
  frames (about a second). The runs come from pose, swipe and two-hand segments, starting
  1 s after GO, and are spread over clips. They are fed in recorded order with their
  recorded time steps, so a tracking model behaves as it does live.
- Without clips, the frames are synthetic noise textures. The result then says
  `"hand_in_frame": false` and the table says "no (synthetic)". MediaPipe skips its landmark
  stage when it finds no hand, so these numbers understate its cost with a hand present.
- `hand_found_rate` shows how many measured frames had a hand found.

**What is measured**, per backend and per `--size` (frames are resized before timing starts):

- **`import_s`**: the first import of `src.vision.backends` and its libraries in this process.
- **`load_ms`**: `create_backend(name)`, which loads the model.
- **`first_inference_ms`**: the first `detect` call. Start = `load_ms` +
  `first_inference_ms`. It does not include `import_s`.
- **Cold or warm**: only the first backend and size measured in a process is cold
  (`first_in_process: true`). Later ones find the libraries initialised and the model files
  in the OS cache, so they are marked warm. Even the first one may read the model from the
  OS file cache. For a cold-start number per backend, run one `--backend` per command.
- **Latency**: `--warmup` frames (default 30) are run untimed. Then each of `--frames`
  (default 300) `detect` calls is timed, giving p50, p95, p99, mean and max (linear
  interpolation). FPS is reported as 1000 / mean and as 1000 / p50.
- **Model**: file name, size in bytes and SHA-256 prefix.
- **Machine**: CPU, cores, memory, macOS version, power source, Python and package versions,
  and the thread variables (`OMP_NUM_THREADS` and others).
- **Provider and threads**: the backend's configured options (`options`, `provider`,
  `threads`). The ONNX backends take the onnxruntime provider (`cpu` or `coreml`) and the
  intra-op thread count from `models/backends.json`; `threads: 0` lets onnxruntime decide.
  MediaPipe's `HandDetector` has no such option and runs its CPU delegate, so the table says
  "CPU delegate". Which providers onnxruntime actually used (CoreML can fall back to the
  CPU) is not exposed by the backend; a backend with a `describe()` method has its answer
  stored in `backend_info`.
- **Hand found rate** on the measured frames, counting a gesture detector's boxes as hands.
  On synthetic frames this shows false detections: the HaGRID reference detector reported a
  hand on every synthetic texture frame in a smoke run.

Close other heavy apps, keep the laptop on power, and run each backend in the same session
when comparing them.

## 4. Hand-labelled joints

The public dataset's joints were made by MediaPipe, so they cannot fairly judge MediaPipe.
These labels are made by a person. The tool shows no model output and pre-fills nothing.

```sh
.venv/bin/python -m benchmarks.tools.label_joints --clips records/clips --n 200            # 21 joints
.venv/bin/python -m benchmarks.tools.label_joints --clips records/clips --n 200 --quick    # wrist + 5 fingertips
.venv/bin/python -m benchmarks.joints_eval --labels records/joint_labels/labels-full.jsonl
```

**Sampling.**

- Frames come from pose segments, starting 1 s after GO (`--kind` adds other kinds).
- Segments are taken round-robin over clips in a seeded order, so every clip and every
  segment gets a frame before any gets a second one.
- Several frames from one segment come from equal slices of it.
- The order is shuffled. The plan is stored in the label file's header, so the same file
  always means the same frames.

Gesture detectors give no joints and are not evaluated. An unknown backend or one without
its model file is refused.

**Labelling.**

- The panel names the next joint, and a hand diagram highlights it. The diagram is a right
  hand, palm to the camera, as seen in the mirrored preview.
- Mouse: drag a box to zoom, click to place a joint. `+` and `-` zoom at the cursor, and `z`
  shows the whole frame.
- `u` or Backspace undoes a joint. `o` marks the asked joint as hidden. Click a visible but
  blurred joint where it is, and use `o` only if you cannot see it.
- `s` skips a frame without one clear hand. Enter saves once every joint is placed.
- `b` goes back one frame, and `q` quits.
- Every frame is written to disk as soon as it is saved. Run the same command to resume.
- A later record for a frame replaces the earlier one.
- Coordinates are pixels of the mirrored frame, which is the image the backends get.

### Joint metrics (`joints__<backend>__<labels>.json`)

**How joints are matched.**

- Each backend runs over each clip in order up to the last labelled frame, with the
  recorded timestamps. A tracking model therefore has the same context it has live.
- On a labelled frame, the backend's landmarks become pixels (x times width, y times height).
- When several hands are returned, the hand with the smallest mean distance to the labels
  counts.

**Metrics.**

- **Hand size**: the longer side of the box around the joints the person marked visible.
  It comes from the labels only, never from a model, so it works in quick mode too. Frames
  with fewer than two visible joints are "unusable".
- **Error**: for each visible labelled joint, the pixel distance to the backend's same joint
  divided by the hand size.
  - mean error and median error are taken over frames where a hand was found;
  - mean error in pixels is also given.
- **PCK@t** (t = 0.05 and 0.1 by default, `--pck`): the share of visible labelled joints with
  error at most t, over frames where a hand was found.
- **PCK@t with misses**: the same, but frames where the backend found no hand count every
  visible joint as a failure. Use this to compare backends that miss different frames.
- **Frame counts**: labelled, skipped by the labeller, unusable, no hand found, and evaluated.

Results are reported per joint, overall, per condition and per prompted pose. Quick-mode
and full-mode files are evaluated separately and must not be pooled, because they cover
different joints.

## 5. Tests

Every tool is tested with synthetic data only: tiny generated videos in a temporary folder,
a scripted fake backend driving the real app, a fake camera and window, and hand-written
label files with expected values worked out by hand. No test opens the camera or posts an OS
event.

```sh
.venv/bin/python -m pytest tests/test_bench_clips_*.py tests/test_bench_speed.py tests/test_bench_joints_*.py -q -p no:cacheprovider
```
