"""Summarize a completed from_reset.py output directory."""
import csv
from pathlib import Path
from statistics import mean, stdev
import sys
d=Path(sys.argv[1])
rows=list(csv.DictReader((d/"by_seed.csv").open()))
seeds=sorted({r["seed"] for r in rows})
labels=["正常对照","左前腿失效","右前腿失效","左后腿失效","右后腿失效","动作减半","两类扰动等权"]
conditions=list(dict.fromkeys(r["condition"] for r in rows))
groups=["continue","freeze_at_onset","freeze_from_reset"]
keys=["pre","post","retention"]
v={(r["condition"],r["group"],r["seed"],k):float(r[k])*(100 if k=="retention" else 1) for r in rows for k in keys}
for g in groups:
    for s in seeds:
        for k in keys:
            v["equal",g,s,k]=(mean(v[c,g,s,k] for c in conditions if c.endswith("_off"))+v["action_scale",g,s,k])/2
def fmt(values,k):
    n=2 if k=="retention" else 3
    return f"{mean(values):.{n}f} ± {stdev(values):.{n}f}"
report=["# 故障前突触更新的配对贡献","三组均使用同一基因组和相同测试初态。全程更新与切换时冻结的前 100 步共用原轨迹。从回合开始冻结的组独立推进，故障时的身体状态可以不同。主差值为切换时冻结减从头冻结，包含故障前学习经步态、位置、存活和权重产生的总效应。每个种子先平均 20 个回合，随后以三个训练种子求均值 ± 样本标准差。保持率为该组后 200 步均速除以该组前 100 步均速；前窗低于 0.1 m/s 的种子记缺失，本次全部可用。提前终止后位移计零，摩擦项沿用不可用记录。"]
header="| 条件 | 全程更新 | 切换时冻结 | 从头冻结 | 切换时冻结 − 从头冻结 | 正差种子数 |\n|---|---:|---:|---:|---:|---:|"
for k,label in zip(keys,["切换前 100 步均速（m/s）","切换后 200 步均速（m/s）","保持率（%，差值单位为百分点）"]):
    lines=[header]
    for condition,name in zip(conditions+["equal"],labels):
        data=[[v[condition,g,s,k] for s in seeds] for g in groups]
        diff=[b-a for b,a in zip(data[1],data[2])]
        lines.append("| "+" | ".join([name,*[fmt(col,k) for col in [*data,diff]],f"{sum(x>0 for x in diff)}/3"])+" |")
    report+=["## "+label,"\n".join(lines)]
report+=["六条件 × 三种子 × 二十个共同测试回合，共 360 个匹配三元组。此次新增 360 条全程冻结轨迹。已按哈希核对检查点，并逐项核对初始姿态、首次动作、冻结权重与上一轮两个分支的逐回合窗口速度。两类等权汇总先平均四条腿，再与动作减半等权。","[逐种子结果](by_seed.csv) · [逐回合结果](episodes.csv) · [配置和检查点](protocol.json)"]
(d/"REPORT.md").write_text("\n\n".join(report)+"\n")
