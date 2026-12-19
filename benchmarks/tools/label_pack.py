"""Joint labelling in a web browser, so teammates can label without Python or the clips.

    .venv/bin/python -m benchmarks.tools.label_pack export --clips records/clips --n 200 --parts 5
    .venv/bin/python -m benchmarks.tools.label_pack import records/label_pack/returned/*.json

`export` picks the frames exactly as `label_joints` does (same seed, same settle), writes one
self-contained HTML page per part with its frames embedded (open it in any browser, no
install), and a zip to share. Each labeller downloads a JSON file from the page and sends it
back. `import` merges those files into records/joint_labels/labels-full.jsonl, the file
`benchmarks.joints_eval` reads. The frames show faces: share the pack only with the team.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

import cv2

from benchmarks.clips.labels import find_clips
from benchmarks.tools.joint_labels import (
    DEFAULT_KINDS,
    FULL_JOINTS,
    JOINT_NAMES,
    LabelFile,
    Sample,
    make_header,
    plan_samples,
)
from benchmarks.tools.label_joints import CONNECTIONS, DIAGRAM, load_images

PACK_VERSION = "label-pack-v1"
PAGE_TEMPLATE = Path(__file__).with_name("label_page.html")
DEFAULT_PACK = Path("records/label_pack")
DEFAULT_LABELS = Path("records/joint_labels/labels-full.jsonl")
JPEG_QUALITY = 90


def split_parts(samples: Sequence[Sample], parts: int) -> list[list[Sample]]:
    """Round-robin, so every part gets a similar mix of poses and moments."""
    if parts < 1:
        raise ValueError("parts must be at least 1")
    return [list(samples[index::parts]) for index in range(parts)]


def page_html(part: int, parts: int, pack_id: str, frames: Sequence[dict]) -> str:
    data = {
        "version": PACK_VERSION,
        "pack": pack_id,
        "part": part,
        "parts": parts,
        "joints": [JOINT_NAMES[index] for index in FULL_JOINTS],
        "diagram": [list(point) for point in DIAGRAM],
        "bones": [list(bone) for bone in CONNECTIONS],
        "frames": list(frames),
    }
    # `</` cannot appear inside the JSON, so it cannot close the script element early.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return PAGE_TEMPLATE.read_text(encoding="utf-8").replace("/*PACK_DATA*/null", payload)


def export(clips_dir: Path, n: int, seed: int, parts: int, out: Path) -> Path:
    clips = find_clips(clips_dir)
    samples = plan_samples(clips, n, seed, DEFAULT_KINDS)
    if not samples:
        raise SystemExit(f"no frames to label in {clips_dir}")
    images = load_images(samples, {clip.clip_id: clip for clip in clips})
    out.mkdir(parents=True, exist_ok=True)
    header = make_header(samples, "full", seed, n, sorted(DEFAULT_KINDS), str(clips_dir))
    pack_id = f"{len(samples)}f-seed{seed}-" + "-".join(sorted({s.clip for s in samples}))[:60]
    (out / "manifest.json").write_text(json.dumps({"version": PACK_VERSION, "pack": pack_id, "header": header}, indent=1))
    pages = []
    for number, part in enumerate(split_parts(samples, parts), 1):
        frames = []
        for sample in part:
            image = images[sample.id]
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise RuntimeError(f"could not encode frame {sample.id}")
            height, width = image.shape[:2]
            frames.append(
                {
                    "id": sample.id,
                    "target": sample.target,
                    "width": width,
                    "height": height,
                    "jpeg": base64.b64encode(encoded.tobytes()).decode("ascii"),
                }
            )
        page = out / f"label-part-{number}-of-{parts}.html"
        page.write_text(page_html(number, parts, pack_id, frames), encoding="utf-8")
        pages.append(page)
    readme = out / "README.txt"
    readme.write_text(README.format(parts=parts, per_part=-(-len(samples) // parts)), encoding="utf-8")
    archive = out / "joint-labelling-pack.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        for path in [readme, *pages]:
            handle.write(path, path.name)
    return archive


def import_labels(manifest_path: Path, files: Sequence[Path], out: Path) -> tuple[int, int]:
    """Merge returned page files into the label file; returns (labelled, skipped) added."""
    manifest = json.loads(manifest_path.read_text())
    header = manifest["header"]
    known = {sample["id"]: sample for sample in header["samples"]}
    label_file = LabelFile.load(out) if out.exists() else LabelFile.create(out, header)
    if label_file.header.get("samples") != header["samples"]:
        raise SystemExit(f"{out} was planned from other frames; use another output path")
    added = [0, 0]
    names = set(JOINT_NAMES)
    for path in files:
        returned = json.loads(Path(path).read_text())
        if returned.get("pack") != manifest["pack"]:
            raise SystemExit(f"{path} belongs to another pack ({returned.get('pack')})")
        for sample_id, result in returned["results"].items():
            if sample_id not in known or sample_id in label_file.records:
                continue
            sample = known[sample_id]
            status = result["status"]
            joints = result.get("joints")
            if status == "labelled":
                if set(joints) != names:
                    raise SystemExit(f"{path}: frame {sample_id} does not have all 21 joints")
                joints = {name: None if joints[name] is None else [round(float(v), 2) for v in joints[name]] for name in JOINT_NAMES}
            elif status != "skipped":
                continue
            label_file.append(
                {
                    "id": sample_id,
                    "clip": sample["clip"],
                    "frame": sample["frame"],
                    "status": status,
                    "joints": joints if status == "labelled" else None,
                    "width": result["width"],
                    "height": result["height"],
                    "labeller": returned.get("labeller") or None,
                    "seconds": result.get("seconds"),
                    "at": result.get("at"),
                }
            )
            added[status != "labelled"] += 1
    return added[0], added[1]


README = """Joint labelling / Eklem etiketleme
==================================

1. Pick ONE part that nobody else has taken (there are {parts}, about {per_part} frames each).
   Kimsenin almadığı BİR parçayı seç ({parts} parça var, her biri yaklaşık {per_part} kare).
2. Open label-part-N-of-{parts}.html in Chrome, Safari or Firefox (double-click). No install.
   label-part-N-of-{parts}.html dosyasını tarayıcıda aç (çift tıkla). Kurulum gerekmez.
3. Type your name, then click the 21 joints in the order the page asks (wrist first, then
   each finger from its base to its tip, thumb first). The diagram shows the next joint.
   Adını yaz, sonra sayfanın istediği sırayla 21 eklemi tıkla (önce bilek, sonra her parmak
   kökünden ucuna, önce başparmak). Şema sıradaki eklemi gösterir.
4. Keys / tuşlar: u undo/geri al, h hidden joint/görünmeyen eklem, s skip frame/kareyi atla,
   Enter save and next/kaydet ve sonraki, b previous frame/önceki kare, mouse wheel zoom/yakınlaştır,
   drag with right button or Shift to move/sağ tuş veya Shift ile sürükle.
5. Your work is saved in the browser as you go (same computer and browser). When done, click
   "Download labels" and send the .json file to Erdem. / Çalışman tarayıcıda kaydedilir (aynı
   bilgisayar ve tarayıcı). Bitince "Download labels"a tıkla ve .json dosyasını Erdem'e gönder.

Click where the joint is, even if blurred; mark it hidden (h) only if you cannot see it.
Bulanık olsa da eklemin olduğu yere tıkla; sadece hiç göremiyorsan gizli (h) işaretle.
The frames show a person's face: do not share this pack outside the team.
Karelerde bir kişinin yüzü var: bu paketi takım dışında paylaşma.
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="benchmarks.tools.label_pack", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("export", help="write the HTML pages and the zip")
    make.add_argument("--clips", type=Path, default=Path("records/clips"))
    make.add_argument("--n", type=int, default=200)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--parts", type=int, default=5)
    make.add_argument("--out", type=Path, default=DEFAULT_PACK)
    merge = commands.add_parser("import", help="merge returned label files")
    merge.add_argument("files", type=Path, nargs="+")
    merge.add_argument("--manifest", type=Path, default=DEFAULT_PACK / "manifest.json")
    merge.add_argument("--out", type=Path, default=DEFAULT_LABELS)
    args = parser.parse_args(argv)
    if args.command == "export":
        archive = export(args.clips, args.n, args.seed, args.parts, args.out)
        print(f"{archive} ({archive.stat().st_size / 1e6:.1f} MB)")
        return 0
    labelled, skipped = import_labels(args.manifest, args.files, args.out)
    print(f"added {labelled} labelled and {skipped} skipped frames to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
