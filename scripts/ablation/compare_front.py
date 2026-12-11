"""Compare paired left/right front-leg 2x2 weight swaps. Write only to the right run."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import numpy as np

left,right=map(Path,sys.argv[1:])
runs={"left":left,"right":right}
cells=("initial_initial","initial_learned","adapted_initial","adapted_learned")
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))
metadata=[json.loads((p/"protocol.json").read_text()) for p in runs.values()]
assert [m["condition"] for m in metadata]==["front_left_off","front_right_off"]
for k in ("checkpoints","cases","dt","post_steps","donor","estimand","decomposition"):
    assert metadata[0][k]==metadata[1][k]
assert metadata[0]["actuator_mask"]!=metadata[1]["actuator_mask"]
data={leg:read(folder/"episodes.csv") for leg,folder in runs.items()}
def ident(r):
    return tuple(r[f] for f in ("seed","test_seed","onset","initial_alive","adapted_alive"))
assert list(map(ident,data["left"]))==list(map(ident,data["right"]))
assert len(data["left"])==len(set(map(ident,data["left"])))==60
seeds=sorted({r["seed"] for r in data["left"]})
for seed in seeds:
    with np.load(left/(seed+".npz")) as l,np.load(right/(seed+".npz")) as r:
        for k in ["onsets","test_seeds",*[s+"_"+v for s in ("initial","adapted") for v in ("q","qd","obs","x","alive","weights")]]:
            np.testing.assert_array_equal(l[k],r[k])
def effects(rows):
    a,b,c,d=[mean(float(r[k]) for r in rows) for k in cells]
    return dict(zip(cells,(a,b,c,d)),weight_initial=b-a,weight_adapted=d-c,
                state_initial=c-a,state_learned=d-b,weight=((b-a)+(d-c))/2,
                state=((c-a)+(d-b))/2,interaction=(d-c)-(b-a),total=d-a)
summary=[]
for scope in ("all","both_alive"):
    for seed in seeds:
        legs={}
        for leg,records in data.items():
            rows=[r for r in records if r["seed"]==seed and (scope=="all" or r["initial_alive"]==r["adapted_alive"]=="1")]
            legs[leg]=effects(rows)
        legs["right_minus_left"]={k:legs["right"][k]-v for k,v in legs["left"].items()}
        for leg,values in legs.items():
            assert abs(values["total"]-values["weight"]-values["state"])<1e-12
            summary.append(dict(sample=scope,seed=seed,leg=leg,n=len(rows),**values))
with (right/"comparison_by_seed.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
parts=["# 前腿故障方向与故障前学习贡献","右前腿运行采用与左前腿相同的三个正式检查点、每个检查点二十个测试种子及原切换时刻。对同一回合交叉使用初始权重和故障前学到的权重，后 200 步全部冻结。受体保留完整仿真状态和存活标记，终止后位移计零。若供体已终止，使用最后一个有效步更新后的权重。两侧的切换前记录（姿态、速度、观测、位置、存活、两套权重）逐元素一致。右前腿的两个原配组合逐步位置和存活标记均与前次右前腿评估完全一致。","下表单位均为 m/s。均值和样本标准差以三个训练种子为单位。权重效应在两种身体状态上等权平均，状态效应在两种权重上等权平均；二者之和等于原配总差。交互项为两种身体状态上的换权重效应之差，单独报告。左右差按同一训练种子配对。"]
labels=["冻结状态＋初始权重","冻结状态＋学到权重","更新状态＋初始权重","更新状态＋学到权重","换权重（冻结状态）","换权重（更新状态）","换状态（初始权重）","换状态（学到权重）","权重贡献","身体状态贡献","交互项","原配总差"]
for scope,label in [("all","全部配对"),("both_alive","故障时两条轨迹均存活")]:
    parts.append("## "+label)
    table=["| 指标 | 左前腿 | 右前腿 | 右减左 |","|---|---:|---:|---:|"]
    for k,title in zip(effects(data["left"]),labels):
        vals=[]
        for leg in ("left","right","right_minus_left"):
            x=[r[k] for r in summary if r["sample"]==scope and r["leg"]==leg]
            vals.append(f"{mean(x):+.4f} ± {stdev(x):.4f}")
        table.append("| "+" | ".join([title,*vals])+" |")
    parts.append("\n".join(table))
parts.append("[逐种子分解](comparison_by_seed.csv) · [右前腿逐回合数据](episodes.csv) · [配置](protocol.json)")
(right/"REPORT.md").write_text("\n\n".join(parts)+"\n")
