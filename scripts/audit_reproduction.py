"""Prepare the handoff index from two completed runs on the original host."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("small", type=Path)
parser.add_argument("replay", type=Path)
args = parser.parse_args()
def read(path):
    return json.loads(path.read_text())
def digest(path, opener=open):
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def media(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of", "json", str(path)])
    stream = json.loads(output)["streams"][0]
    assert stream == dict(width=1200,height=372,avg_frame_rate="20/1",nb_read_frames="1001")
    return stream

baseline = "b2a6b121"
subprocess.run(["git", "diff", "--exit-code", baseline, "--", "evidence/formal", "evidence/paired",
                "results", "config", "REPORT.md"], cwd=root, check=True)
index = dict(original_commit=baseline, original_tracked_results_unchanged=True, runs={})
for label, directory in vars(args).items():
    out = directory.resolve()
    verification = read(out/"verification.json")
    assert verification["small"] == (label=="small") and verification["runs"] == 9
    for filename, expected in verification["files"].items():
        assert digest(out/filename) == expected
    audit = read(out/"evidence/formal/audit.json")
    index["runs"][label] = dict(directory=str(out), verification=verification,
        budget=read(out/"config/formal_budget.json")["es_live_steps"],
        training=[{k:r[k] for k in ("seed","model","training_steps","active_seconds","sampled_peak_MiB")}
                  for r in audit["runs"]],
        video=media(out/"results/front_left_median.mp4"))
paired = Path("evidence/paired")
for pattern, opener in [("*/*/*.npz",open),("*/*/*.csv.gz",gzip.open)]:
    files = sorted((root/paired).glob(pattern))
    assert len(files) == 54
    for original in files:
        assert digest(original,opener) == digest(args.replay/original.relative_to(root),opener), original
    index.setdefault("exact_trajectory_files",{})[pattern] = len(files)
video = Path("results/front_left_median.mp4")
compare = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(root/video),
    "-i", str(args.replay/video), "-lavfi", "psnr", "-f", "null", "-"],
    check=True, capture_output=True, text=True)
psnr = re.search(r"PSNR .* average:([\d.inf]+) min:([\d.inf]+)", compare.stderr)
assert psnr is not None
index["decoded_video_psnr_db"] = dict(average=psnr[1], minimum=psnr[2])
path = root/"evidence/reproduction/index.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(index, indent=2)+"\n")
print(path)
