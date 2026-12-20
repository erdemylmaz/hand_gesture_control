# Colab cell: what this VM offers before anything is built or restored on it (stdlib only, no Drive):
#   colab exec -s SESSION -f training/colab/vm_check.py --timeout 120
# Prints the GPU, CPUs, RAM, free disk at /content, and which full-v1 build fits a full restore here
# (shards + labels on disk + the restore's 15 GB reserve; sizes from training/README.md).
import os
import shutil
import subprocess

disk = shutil.disk_usage("/content")
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
gpu = "none"
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() or "none"
print(f"VM gpu={gpu}; cpus={os.cpu_count()}; ram={ram / 1e9:.1f} GB; /content free={disk.free / 1e9:.1f} GB of {disk.total / 1e9:.1f} GB")
needs = {
    "originals (default build)": 117,
    "--max-side 512": 68,
    "--max-side 512 --reencode-quality 90": 52,
}
for build, need in needs.items():
    print(f"full restore of {build}: needs ~{need} GB -> {'fits' if disk.free / 1e9 >= need else 'DOES NOT FIT'}")
