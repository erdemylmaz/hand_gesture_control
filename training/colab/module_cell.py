# Colab cell: run one `python -m ...` command from /content/code and stream its output.
#
#   colab exec -s SESSION -f training/colab/module_cell.py --timeout 0 \
#     --env HG_CMD="training.full_train probe --units-per-hour 1.76"
#   colab exec -s SESSION -f training/colab/module_cell.py --timeout 0 \
#     --env HG_CMD="training.full_train check --units-per-hour 1.76 --batch 64"
#
# For short foreground steps (probe, preflight check). Long jobs go through run_cell.py (launch.sh),
# which keeps the VM alive and restarts the runner.
import os
import shlex
import subprocess
import sys

command = [sys.executable, "-m"] + shlex.split(os.environ["HG_CMD"])
print("+", " ".join(command), flush=True)
completed = subprocess.run(command, cwd="/content/code")
print(f"exit {completed.returncode}", flush=True)
