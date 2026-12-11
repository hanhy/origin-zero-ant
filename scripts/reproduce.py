"""Run in the project venv. Every invocation creates a new, isolated output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["train", "replay"])
parser.add_argument("--small", action="store_true", help="1.5M live ES steps per policy instead of 18M")
args = parser.parse_args()
if args.small and args.mode != "train":
    parser.error("--small requires train")
base = root / "reproductions"
base.mkdir(exist_ok=True)
out = Path(tempfile.mkdtemp(prefix=("small" if args.small else args.mode) + "-", dir=base))
print(out, flush=True)
os.chdir(out)
(out / ".cache/tmp").mkdir(parents=True)
(out / ".venv").symlink_to(root / ".venv", target_is_directory=True)
shutil.copytree(root / "scripts", out / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(root / "config", out / "config")
def copy(rel):
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / rel, out / rel)
def read(path):
    return json.loads(path.read_text())
def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def run(rel):
    with (out / "run.log").open("a") as log:
        print(rel, file=log, flush=True)
        subprocess.run([sys.executable, "-u", str(out / rel)], check=True, stdout=log, stderr=subprocess.STDOUT)
for rel in ["evidence/smoke/perturbations.json", "evidence/environment.json", "evidence/requirements.txt"]:
    copy(Path(rel))
if args.mode == "train":
    if args.small:
        path = out / "config/formal_budget.json"
        budget = read(path)
        budget["es_live_steps"] = 1500000
        write(path, budget)
    run("scripts/formal/run_jobs.py")
    run("scripts/formal/audit.py")
else:
    audit = Path("evidence/formal/audit.json")
    copy(audit)
    for row in read(root / audit)["runs"]:
        folder = audit.parent / str(row["seed"]) / row["model"]
        copy(folder / "models" / f"{row['training_steps']}.msgpack")
        shutil.copytree(root / folder / "validation", out / folder / "validation")
for step in ["paired/evaluate", "paired/audit", "materials/video", "materials/report"]:
    run(f"scripts/{step}.py")
metrics = read(out / "evidence/paired/summary.json")
products = sorted((out / "results").iterdir()) + [out / "REPORT.md"]
assert len(products) == 8 and all(p.stat().st_size for p in products)
result = dict(mode=args.mode, small=args.small, episodes=metrics["episodes"],
              scheduled_steps=metrics["scheduled_rows"], live_steps=metrics["live_steps"],
              runs=read(out / "evidence/formal/audit.json")["complete_count"],
              files={str(p.relative_to(out)):sha(p) for p in products})
if args.mode == "replay":
    # Zero tolerance on machine-readable numbers, including every seed and curve point.
    for name in ["manifest.json", "episodes.csv", "metrics_by_seed.csv", "recovery_by_seed.csv", "summary.json"]:
        rel = Path("evidence/paired") / name
        assert sha(root / rel) == sha(out / rel), f"Exact reproduction failed: {rel}"
    for name in ["summary.csv", "video_selection.json"]:
        rel = Path("results") / name
        assert sha(root / rel) == sha(out / rel), f"Exact reproduction failed: {rel}"
    result["original_product_hash_match"] = {str(p.relative_to(out)):sha(p)==sha(root/p.relative_to(out)) for p in products}
with (out / "REPORT.md").open("a") as report:
    report.write("\n## 第八项复现范围\n\n" + ("复用第五项九个最终模型与正常验证日志，重新模拟并审计全部评估；逐回合指标、恢复曲线、汇总表及视频选样与原件逐字节一致。" if args.mode=="replay" else
        f"从随机初始化训练九次，每个进化模型每种子 {read(out/'config/formal_budget.json')['es_live_steps']:,} 步，PPO 按同种子墙钟配平。") +
        f"本次验证 {metrics['episodes']:,} 个回合、{metrics['scheduled_rows']:,} 个计划控制步。\n")
result["files"]["REPORT.md"] = sha(out / "REPORT.md")
write(out / "verification.json", result)
print(json.dumps(result, ensure_ascii=False), flush=True)
