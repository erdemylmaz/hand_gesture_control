# Training

Everything here runs on Colab; nothing is imported by the app. Pilots: `pilot.py` with `pilot_config.json`
(subset-v1, 48k train images). Full runs (yolo26n and yolo26s): `full.py` (data) and `full_train.py` (training) with
`full_config.json`. Colab cells and helpers are in `colab/`.

## Full training runs: joints-yolo26n-full and joints-yolo26s-full on full-v1

Two runs train at the same time on two GPU sessions, on the same data and train arguments; they differ
only in the model (`runs` in `full_config.json`, picked with `--run`):

| Run | Warm start (Drive) | Fallback | Compared with | Unit share |
|---|---|---|---|---|
| `joints-yolo26n-full` | `hand-gesture/runs/joints-yolo26n/weights/best.pt` | `yolo26n-pose.pt` | pilot `joints-yolo26n` | 54 |
| `joints-yolo26s-full` | `hand-gesture/runs/joints-yolo26s/weights/best.pt` | `yolo26s-pose.pt` | pilot `joints-yolo26s` | 81 |

Budget: 150 units in total (balance 194.5, so the watcher's shared floor is **44.5**). About 135 go to
training, split so both runs get the same epoch count (yolo26s costs ~1.5x per image: 10.12 against 6.74
min per pilot epoch on a T4); the rest pays for the data build, the probes, the rehearsal and a margin.
Each run's share (`train_units`) sets its epoch count and is frozen in its `plan.json` at the first start.
It is also the run's spending cap: the runner counts the units of every session of that run
(`runs/<name>/spend.json`) and does not start an epoch that would end past its share minus the evaluation
time, so a slow run ends `interrupted` (evaluated and exported) instead of eating the other run's units.
Each run has its own status file (`hand-gesture/status/<session>.json`) and Drive paths (`runs/<name>/`,
`export/<name>.onnx`, `results/<name>.json`).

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
(the pilots' processing, train ~49 GB, ~68 GB to restore) or `--reencode-quality 85` (~50 GB) or both with
quality 90 (~33 GB, ~52 GB to restore); these numbers are scaled from 400 sampled train images.

**Check the GPU VM disk before the build.** Open one session of the GPU type you expect to train on and run
`colab exec -s $P -f training/colab/vm_check.py --timeout 120`: it prints the GPU, CPUs, RAM, free disk at
`/content` and which build fits a full restore. If the originals do not fit, add `--max-side 512` to the build
in step 1 (or `--max-side 512 --reencode-quality 90` if even that does not fit).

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
  training/colab/launch.sh $S 44.5
nohup python3 training/colab/watch.py --sessions $S --floor 44.5 --max-relaunches 6 \
  > training/colab/logs/watch-$S.log 2>&1 &
tail -f training/colab/logs/watch-$S.log
```

`build` = manifest (annotations download, 821,458 + 12,000 images, Drive `hand-gesture/full-v1/full-v1.json.gz`)
→ labels → fetch (one shard after another, each copied to Drive `full-v1/shards/` and listed in
`full-v1/marker.json` only when its copy is complete and the right size). The watcher prints one line per
shard. When the build ends, the keep-alive cell flushes Drive, marks the run done, and the watcher stops
the VM. A rerun of the same command resumes from the marker. On every rerun the build first compares each
listed file with its Drive copy and unlists the ones that are missing or short (a VM lost while Drive was
still uploading), so they are fetched again; `restore` makes the same check on every listed file and
refuses to start when one differs, also for a one-shard probe restore.

- Drive write failure: the build stops with `Drive write failed: shard-00NN.tar ...`; the marker lists only
  complete shards, so Drive stays valid. The local tars in `/content/hg/full-build/stage` survive only as
  long as that VM: the keep-alive cell flushes Drive and releases the VM about 10 minutes after the stop
  (and `launch.sh` on the same VM does not restart a finished run). So a rerun on a new session usually
  fetches the one or two unlisted shards again (a few minutes each). To reuse the local tars instead, act
  within those minutes on the same VM with
  `colab exec -s $S -f training/colab/module_cell.py --timeout 0 --env HG_CMD="training.full fetch"`.
  After fixing the space, rerun; or rerun with `HG_EXTRA="... --reencode-quality 85"` (the remaining train
  shards come out ~half the size; each shard records its encoding).
- Options: `--shard-images` (25,000), `--max-side`, `--reencode-quality`, `--keep-local`, `--workers` (64).
- GPU VM disk too small for the originals (the restore says so before extracting anything): build a smaller
  copy into its own Drive folder, keeping the first one intact, and restore from it:
  `HG_EXTRA="--subset-manifest /content/hg/subset-v1.json.gz --drive-dir /content/drive/MyDrive/hand-gesture/full-v1-s512 --max-side 512"`
  for the build, then `HG_DRIVE_DIR=/content/drive/MyDrive/hand-gesture/full-v1-s512` in the environment of every
  `prepare_bg.sh` call.
- Restore with `training/colab/prepare_bg.sh SESSION`, not a blocking `colab exec ... prepare_full.py --timeout 0`:
  it starts the restore as a background process on the VM and polls it with short execs. A blocking exec can hang
  for good when the client loses its connection; on 21 Dec one waited 14 h on an idle L4 (about 40 units).
  Wrap the other one-off execs (check, probe, fetch) in the shell's `timeout` for the same reason.

### 2. Probe both models on the GPU type (one session, small restore, ~25 min)

```sh
P=hgp                                     # one GPU session of the type to train on (T4, L4, A100, ...)
colab drivemount -s $P && training/colab/sync_code.sh $P
colab exec -s $P -f training/colab/vm_check.py --timeout 120                              # disk, RAM, CPUs
HG_TRAIN_SHARDS=1 training/colab/prepare_bg.sh $P                                       # pip + val/test + 1 train shard
colab usage                               # this GPU's units/hour (U): see the note below
mkdir -p training/results/full
for R in joints-yolo26n-full joints-yolo26s-full; do
  colab exec -s $P -f training/colab/module_cell.py --timeout 0 \
    --env HG_CMD="training.full_train probe --run $R --batches 32,64,128 --units-per-hour U"
  colab download -s $P /content/hg/probe-$R.json training/results/full/probe-$R.json
  python3 -m training.full_train plan --run $R --probe training/results/full/probe-$R.json --units-per-hour U
done
python3 -m training.full_train split --total-units 135 \
  --run joints-yolo26n-full:MIN_N:U --run joints-yolo26s-full:MIN_S:U
```

`colab usage` reports the burn rate of all running sessions together: read U while this GPU session is the
only one up (stop `hgdata` first), or subtract the others (a CPU session is 0.26/h).

The probe trains one epoch of 12,800 images per batch size with the run's COCO-pretrained weights on
hardlinked copies (so the real label caches are untouched), measures steady seconds per batch, one val pass
(6k) and GPU memory, and writes `minutes_per_epoch` for 821,458 images plus the plan at that rate. It drops
the page cache before each batch size (`cold_page_cache: true` in the JSON when that worked), because the
real run reads 98 GB that do not fit in RAM; even so the probe reads far fewer files than an epoch, so
compare the first real epoch with the plan (step 3). Pick one batch per model (a batch whose probe reports
an error, e.g. out of memory, is not usable; yolo26s needs more GPU memory). `MIN_N` and `MIN_S` are the
`minutes_per_epoch` of the chosen batches; `split` prints the `train_units` per run that give both the same,
largest epoch count within 135 units (preliminary: rerun it in step 3 with the real restore minutes) (T4-like example: 112 and 168 min per epoch at 1.76 units/h give 12
epochs each with 54.4 and 80.5 units). If the two sessions will be different GPU types, give each run its own
U (and probe each type).

### 2b. Rehearse the session lifecycle (on the probe session, ~20 min)

The keep-alive cell's Drive flush, the watcher's pull and the VM release have only run against stubs.
Before the real runs, train one short epoch on the partial restore under its own name (its own Drive run
folder, result and ONNX; the real runs are untouched):

```sh
HG_RUNNER=training.full_train \
  HG_EXTRA="--run joints-yolo26n-full --name joints-yolo26n-full-rehearsal --allow-partial --epochs 1 --batch B_N" \
  training/colab/launch.sh $P 44.5 2
python3 training/colab/watch.py --sessions $P --floor 44.5 --max-relaunches 1
```

Expect, in order: one `epoch 1/1` line, `evaluate`, `finished`, `flushed` (Drive flushed and unmounted), the
watcher pulling `training/results/pilots/joints-yolo26n-full-rehearsal.json`, then the VM released. That
ends the probe session; the runs train on two new sessions (step 3), which restore everything anyway.

### 3. Train both runs (two GPU sessions, one watcher)

Two new sessions, `hgfull-n` for yolo26n and `hgfull-s` for yolo26s. Restore both first:

```sh
for G in hgfull-n hgfull-s; do
  colab drivemount -s $G && training/colab/sync_code.sh $G
  training/colab/prepare_bg.sh $G          # full restore; ends with "PREPARED in Ns"
done
M=25                                     # restore minutes: the larger PREPARED time, rounded up
python3 -m training.full_train split --total-units 135 --budget restore_minutes=$M \
  --run joints-yolo26n-full:MIN_N:U --run joints-yolo26s-full:MIN_S:U
```

then, for each run, with its batch `B`, its units/hour `U` and its share `T` from that `split`, check both
before launching either:

```sh
G=hgfull-n R=joints-yolo26n-full B=64 U=1.76 T=54.4     # and: G=hgfull-s R=joints-yolo26s-full B=... U=... T=...
X="--run $R --units-per-hour $U --batch $B --budget restore_minutes=$M --budget train_units=$T"
timeout 1200 colab exec -s $G -f training/colab/module_cell.py --timeout 0 --env HG_CMD="training.full_train check $X"
```

Both `check` outputs must show the same `new_plan.epochs`. Then launch each (same `G`, `R`, `X`):

```sh
HG_RUNNER=training.full_train HG_EXTRA="$X" training/colab/launch.sh $G 44.5 2 $U
```

and start one watcher for both:

```sh
nohup python3 training/colab/watch.py --sessions hgfull-n,hgfull-s --floor 44.5 --max-relaunches 10 \
  > training/colab/logs/watch-full.log 2>&1 &
```

**Run `check` before every launch**: it prints the decision (start/resume/evaluate), the run, its warm
start, its share and the plan without writing anything. Any error exit of `run` ends with the keep-alive cell
releasing the VM, so a launch that would fail costs a new session (Erdem's sign-in) and a full restore;
`check` catches the same errors first. Launch only when it says what you expect. `check` does not know the
deadlines: it can say `resume` where `run` finds no time left in the share and only evaluates; the `share`
line at launch is the authority.

The first start freezes the plan in Drive `hand-gesture/runs/<run>/plan.json` (epochs, `train_units`, the
formula and every input); every later launch resumes with those epochs. The runner warm-starts from the
run's pilot `best.pt` on Drive (falls back to the COCO weights of the same size, recorded in the plan),
copies `last.pt`, `best.pt`, `results.csv` to Drive after every epoch and prints one watcher line per epoch.

Deadlines: the last argument of `launch.sh` is the burn rate it uses; give the session's own `U`, not the
`colab usage` total. With two sessions, a deadline from the combined rate would stop the longer yolo26s run
early (it assumes both burn until the floor, but yolo26n finishes first). Each run is held to its own share
instead (the `share` line at launch shows when this session's share ends), and the watcher's floor 44.5 stops
both sessions only if the shares were overrun. A resume with less than one epoch left before its share or
deadline trains nothing and evaluates the last checkpoint (`interrupted`, with the reason); a first start
that late refuses to start. The watcher stops a session one poll after its run is done and keeps watching
the other.

After epoch 1 of each run, compare its minutes (watcher line) with the plan's `minutes_per_epoch`. If it is
more than ~10% slower (e.g. cold disk reads of the full set), re-target before the cosine schedule goes far:
`python3 -m training.full_train plan --run R --units-per-hour U --minutes-per-epoch <epoch 1 minutes> --budget train_units=T`
gives the epoch count; pause and resume with `--set-epochs N` (step 4). Keep both runs at the same epoch
count unless the budget forces otherwise.

### 4. Resume after a session loss

Unattended, on the server: create the session, start the resume, then sign in to Drive within 20 minutes (the
session is stopped otherwise, so it does not bill while it waits):

```sh
colab new -s hgfull-s2 --gpu L4
setsid nohup training/colab/resume_full.sh hgfull-s2 joints-yolo26s-full 2.73 44.5 64 20 \
  > training/colab/logs/resume-hgfull-s2.log 2>&1 < /dev/null &
colab drivemount -s hgfull-s2      # Erdem: the Drive sign-in
```

The same steps by hand:

```sh
G=hgfull-n2 R=joints-yolo26n-full      # a new GPU session for the run that lost its session
colab drivemount -s $G && training/colab/sync_code.sh $G
training/colab/prepare_bg.sh $G                                       # full restore + saved label caches
X="--run $R --units-per-hour $U --batch $B"
timeout 1200 colab exec -s $G -f training/colab/module_cell.py --timeout 0 --env HG_CMD="training.full_train check $X"
HG_RUNNER=training.full_train HG_EXTRA="$X" training/colab/launch.sh $G 44.5 2 $U
```

The running watcher reports the lost session as `gone` and keeps watching the other one; start a second
watcher for the new session only (`--sessions hgfull-n2 --floor 44.5`, same floor). The runner finds
`last.pt`, `plan.json` and `spend.json` on Drive and resumes (a different `--epochs` or `train_units` is
ignored and noted: the plan is frozen); the share left is the plan's `train_units` minus the units of the
run's earlier sessions. Up to one epoch of work is lost per session loss, and a lost session's units are
counted only up to its last epoch end (at most one epoch's units uncounted).

- Pause at the next epoch end (no evaluation, VM released):
  `touch /tmp/STOP && colab upload -s $G /tmp/STOP /content/drive/MyDrive/hand-gesture/runs/$R/STOP`.
  Delete that file on Drive before resuming.
- Change the epoch count (e.g. budget left after a loss-free run): resume with `--set-epochs N` in `X`; the
  cosine schedule is re-targeted from the current epoch (the checkpoint is patched on every resume to match
  `plan.json`). More epochs need a larger share: `--set-epochs N --budget train_units=T` changes both in
  the plan (`plan --run R --budget train_units=T ...` shows what T allows). A share alone is ignored.
- Start over (keeps the old run as `runs/<run>.aside-<time>`, with its spend and result):
  `--fresh --units-per-hour U --budget train_units=T` in `X`, with T what is really left for that run: the
  new run starts a new spend count.

### 5. End: evaluation and export (automatic, per run)

After the last epoch (or a deadline or share stop), `best.pt` is evaluated on the val and test splits (the
pilots' 6k + 6k, at the pilots' batch 32 whatever the training batch: `eval_batch` in `full_config.json`),
exported to Drive `hand-gesture/export/<run>.onnx` (dynamic, checked at 320, 416, 512) and the result goes to
Drive `hand-gesture/results/<run>.json` (plan, share, units used, per-epoch metrics, test metrics next to its
pilot's). The watcher pulls the JSON to `training/results/pilots/<run>.json` on the server; the ONNX stays
on Drive. If evaluation or export failed after training, the same launch command evaluates again without
training.

### Cost formula (`training.full_train.plan_epochs`, per run)

```
minutes_per_epoch = (ceil(821458 / batch) * seconds_per_batch + val_seconds) / 60      # from the probe
available         = train_units / units_per_hour * 60                                  # the run's share
sessions          = ceil(hours / max_session_hours) + session_losses                   # 24 h, 1 loss; the count with the most epochs
overhead          = sessions * restore_minutes + cache_minutes + eval_export_minutes
                    + (sessions - 1) * minutes_per_epoch                                 # one lost epoch per extra session
epochs            = min(max_epochs, floor((available - overhead) / (minutes_per_epoch * safety)))   # safety 1.10
```

A session count is used only when it allows more epochs, so more units never mean fewer epochs. `split` finds
the largest epoch count E that every run reaches with `units_for_epochs(E)` summing to at most the total,
then hands out the rest in proportion without giving any run one more epoch; give it the same `--budget`
values as the runs. Budget values
live in `full_config.json` (`budget`, and `runs.<run>.budget` for the shares) and can be overridden with
`--budget key=value`. Example: a T4 at 1.76 units/h and 112 / 168 min per epoch gives 12 epochs each, 52.1 +
77.1 units predicted with one session loss per run. The watcher's floor (44.5 = 194.5 - 150) stays the hard
stop for everything.
