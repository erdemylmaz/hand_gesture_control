# Training

Everything here runs on Colab; nothing is imported by the app. Pilots: `pilot.py` with `pilot_config.json`
(subset-v1, 48k train images). Full run: `full.py` (data) and `full_train.py` (training) with
`full_config.json`. Colab cells and helpers are in `colab/`.

## Full training run: joints-yolo26n on full-v1

All commands run on the always-on server `erdeminyo`, never on the Mac. The supervisor creates the Colab
sessions and mounts Drive (the mount needs Erdem's browser sign-in); the code only waits for
`/content/drive/MyDrive`.

| Data | Images | Size |
|---|---|---|
| train: every image of the official train split (all 57,656 train people) | 821,458 | 97.1 GB of original JPEGs (33 shards of 25,000, ~2.9 GB each) |
| val, test: subset-v1's images, processed as for the pilots (long side 512, q95) | 6,000 + 6,000 | 0.7 GB (`shard-0000.tar`) |
| joint labels (`labels-joints.tar.gz`) | 833,458 files | 0.22 GB packed, 3.3 GB on disk |

On a GPU VM a full restore needs about 117 GB free (shards 98 GB, labels 3.4 GB, 15 GB reserve); the
restore stops with a clear message when the disk is smaller. A smaller build is `--max-side 512`
(the pilots' processing, train ~49 GB) or `--reencode-quality 85` (~50 GB) or both with quality 90 (~33 GB);
these numbers are scaled from 400 sampled train images.

### 0. Server shell

```sh
ssh erdeminyo
export PATH="$HOME/bin:$PATH"            # colab and the caffeinate shim (scripts add it too)
cd ~/hand_gesture_control && git pull --ff-only
mkdir -p training/colab/logs
```

### 1. Data build on a CPU session (once; ~0.26 units/h)

```sh
S=hgdata                                  # CPU session, created by the supervisor
colab drivemount -s $S                    # Erdem signs in from the browser
training/colab/sync_code.sh $S
colab upload -s $S training/manifests/subset-v1.json.gz /content/hg/subset-v1.json.gz
HG_RUNNER=training.full HG_COMMAND=build HG_EXTRA="--subset-manifest /content/hg/subset-v1.json.gz" \
  training/colab/launch.sh $S 104.5
nohup python3 training/colab/watch.py --sessions $S --floor 104.5 --max-relaunches 6 \
  > training/colab/logs/watch-$S.log 2>&1 &
tail -f training/colab/logs/watch-$S.log
```

`build` = manifest (annotations download, 821,458 + 12,000 images, Drive `hand-gesture/full-v1/full-v1.json.gz`)
→ labels → fetch (one shard after another, each copied to Drive `full-v1/shards/` and listed in
`full-v1/marker.json` only when its copy is complete and the right size). The watcher prints one line per
shard. When the build ends, the keep-alive cell flushes Drive, marks the run done, and the watcher stops
the VM. A rerun of the same command resumes from the marker (and reuses local shard tars).

- Drive write failure: the build stops with `Drive write failed: shard-00NN.tar ...`; the marker lists only
  complete shards and the local tars stay in `/content/hg/full-build/stage`. Fix the space and relaunch, or
  relaunch with `HG_EXTRA="... --reencode-quality 85"` (the remaining train shards come out ~half the size;
  each shard records its encoding).
- Options: `--shard-images` (25,000), `--max-side`, `--reencode-quality`, `--keep-local`, `--workers` (64).
- GPU VM disk too small for the originals (the restore says so before extracting anything): build a smaller
  copy into its own Drive folder, keeping the first one intact, and restore from it:
  `HG_EXTRA="--subset-manifest /content/hg/subset-v1.json.gz --drive-dir /content/drive/MyDrive/hand-gesture/full-v1-s512 --max-side 512"`
  for the build, then `--env HG_DRIVE_DIR=/content/drive/MyDrive/hand-gesture/full-v1-s512` on every
  `prepare_full.py` call.

### 2. Probe each candidate GPU (small restore, ~10 min each)

```sh
P=hgp-l4                                  # GPU session of the type to price (T4, L4, A100, H100, G4)
colab drivemount -s $P && training/colab/sync_code.sh $P
colab exec -s $P -f training/colab/prepare_full.py --timeout 0 --env HG_TRAIN_SHARDS=1   # pip + val/test + 1 train shard
colab usage                               # note this GPU's units/hour (U)
colab exec -s $P -f training/colab/module_cell.py --timeout 0 \
  --env HG_CMD="training.full_train probe --batches 32,64,128 --units-per-hour U"
mkdir -p training/results/full && colab download -s $P /content/hg/probe-full.json training/results/full/probe-$P.json
python3 -m training.full_train plan --probe training/results/full/probe-$P.json --units-per-hour U
```

The probe trains one epoch of 12,800 images per batch size on hardlinked copies (so the real label caches
are untouched), measures steady seconds per batch, one val pass (6k), GPU memory, and writes
`minutes_per_epoch` for 821,458 images plus the plan at that rate. Pick the GPU and batch with the lowest
`units_per_epoch` (a batch whose probe reports an error, e.g. out of memory, is not usable). Stop probe
sessions you do not keep (`colab stop -s $P`); the cheapest one can go on to step 3 (its partial restore is
extended, not redone).

### 3. Train

```sh
G=hgfull                                  # the chosen GPU session (or the probe session kept)
colab exec -s $G -f training/colab/prepare_full.py --timeout 0      # full restore; prints its minutes
colab exec -s $G -f training/colab/module_cell.py --timeout 0 \
  --env HG_CMD="training.full_train check --units-per-hour U --batch B --budget restore_minutes=R"
HG_RUNNER=training.full_train HG_EXTRA="--units-per-hour U --batch B --budget restore_minutes=R" \
  training/colab/launch.sh $G 104.5 2
nohup python3 training/colab/watch.py --sessions $G --floor 104.5 --max-relaunches 10 \
  > training/colab/logs/watch-$G.log 2>&1 &
```

`R` = the minutes `prepare_full.py` took (default 20). `check` prints the decision (start/resume/evaluate)
and the plan without writing anything; launch only when it says what you expect. The first start freezes
the plan in Drive `hand-gesture/runs/joints-yolo26n-full/plan.json` (epochs, the formula and every input);
every later launch resumes with those epochs. The runner warm-starts from Drive
`hand-gesture/runs/joints-yolo26n/weights/best.pt` (falls back to `yolo26n-pose.pt`, recorded in the plan),
copies `last.pt`, `best.pt`, `results.csv` to Drive after every epoch and prints one watcher line per epoch.
`launch.sh` sets the hard deadline from the balance, the floor and the burn rate; the runner does not start an
epoch that would end after it, so evaluation and export still happen before the floor.

### 4. Resume after a session loss

```sh
G=hgfull2                                 # new GPU session, same type if possible
colab drivemount -s $G && training/colab/sync_code.sh $G
colab exec -s $G -f training/colab/prepare_full.py --timeout 0      # full restore + saved label caches
HG_RUNNER=training.full_train HG_EXTRA="--units-per-hour U --batch B" training/colab/launch.sh $G 104.5 2
nohup python3 training/colab/watch.py --sessions $G --floor 104.5 --max-relaunches 10 \
  > training/colab/logs/watch-$G.log 2>&1 &
```

The runner finds `last.pt` and `plan.json` on Drive and resumes (a different `--epochs`/`--units-per-hour` is
ignored and noted). Up to one epoch of work is lost per session loss.

- Pause at the next epoch end (no evaluation, VM released):
  `touch /tmp/STOP && colab upload -s $G /tmp/STOP /content/drive/MyDrive/hand-gesture/runs/joints-yolo26n-full/STOP`.
  Delete that file on Drive before resuming.
- Change the epoch count (e.g. budget left after a loss-free run): resume with `HG_EXTRA="--set-epochs N"`; the
  cosine schedule is re-targeted from the current epoch.
- Start over (keeps the old run as `runs/joints-yolo26n-full.aside-<time>`): `HG_EXTRA="--fresh --epochs N ..."`.

### 5. End: evaluation and export (automatic)

After the last epoch (or a deadline stop), `best.pt` is evaluated on the val and test splits (the pilots'
6k + 6k), exported to Drive `hand-gesture/export/joints-yolo26n-full.onnx` (dynamic, checked at 320, 416,
512) and the result goes to Drive `hand-gesture/results/joints-yolo26n-full.json` (plan, per-epoch metrics,
test metrics next to the pilot's). The watcher pulls the JSON to
`training/results/pilots/joints-yolo26n-full.json` on the server; the ONNX stays on Drive. If evaluation or
export failed after training, the same launch command evaluates again without training.

### Cost formula (`training.full_train.plan_epochs`)

```
minutes_per_epoch = (ceil(821458 / batch) * seconds_per_batch + val_seconds) / 60      # from the probe
available         = train_units / units_per_hour * 60                                  # train_units = 75
sessions          = ceil(hours / max_session_hours) + session_losses                   # iterated; 24 h, 1 loss
overhead          = sessions * restore_minutes + cache_minutes + eval_export_minutes
                    + (sessions - 1) * minutes_per_epoch                                 # one lost epoch per extra session
epochs            = min(max_epochs, floor((available - overhead) / (minutes_per_epoch * safety)))   # safety 1.10
```

Budget values live in `full_config.json` (`budget`) and can be overridden with `--budget key=value`. Example:
a T4 at 1.76 units/h and 112 min per epoch gives 18 epochs in 3 sessions, 73.6 units predicted with one
loss (60 without). The watcher's floor (104.5 = 194.5 - 90) stays the hard stop for everything.
