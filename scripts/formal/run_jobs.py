"""Detached, serial formal runs. Relaunching resumes the first incomplete run."""
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parents[2]
base=root/"evidence/formal"
base.mkdir(parents=True,exist_ok=True)
lock=(base/".queue.lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
budget=json.loads((root/"config/formal_budget.json").read_text())
total=int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.total","--format=csv,noheader,nounits"],text=True).strip())
for seed in budget["training_seeds"]:
    for model in budget["order_per_seed"]:
        path=base/str(seed)/model
        path.mkdir(parents=True,exist_ok=True)
        if (path/"complete.json").exists():
            continue
        entry="ppo" if model=="ppo" else "es"
        with (path/"worker.log").open("a") as log,(path/"gpu.csv").open("a",buffering=1) as samples:
            worker=subprocess.Popen([str(root/".venv/bin/python"),"-u",str(root/f"scripts/formal/{entry}.py"),model,str(seed)],
                cwd=root,stdout=log,stderr=subprocess.STDOUT)
            print(time.strftime("%FT%T"),seed,model,"started",worker.pid,flush=True)
            writer=csv.writer(samples)
            while worker.poll() is None:
                rows=subprocess.check_output(["nvidia-smi","--id=0","--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits"],text=True).splitlines()
                memory=next((int(r.split(",")[1]) for r in rows if r.split(",")[0].strip()==str(worker.pid)),0)
                writer.writerow([time.time(),worker.pid,memory])
                if memory>total/4:
                    worker.terminate()
                    worker.wait()
                    raise RuntimeError(f"{model} exceeded {total/4} MiB")
                time.sleep(2)
            if worker.returncode or not (path/"complete.json").exists():
                raise RuntimeError(f"{seed}/{model} exit {worker.returncode}: see worker.log")
            print(time.strftime("%FT%T"),seed,model,"finished",flush=True)
