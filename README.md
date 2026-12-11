<p align="center">
  <img src="assets/OriginZero.png" alt="Origin Zero" width="512">
</p>

# Origin Zero · 当一条腿突然失效，机器人还能走多远？

**第 529 步，左前腿的两个电机同时失去驱动力。** 三个模型从同一初始条件出发，谁也没收到预警。盯住画面下方的位移：姿势还能撑住，速度却可能已经归零。

[![左前腿失效时，可塑性模型、固定权重基线和 PPO 在同一回合的并排画面](OriginZero_Ant_Report/screenshots/step_529.png)](results/front_left_median.mp4)

[看完整回合](results/front_left_median.mp4) · [看 107 秒中文解说](OriginZero_Ant_Report/成果短片/OriginZero_成果短片.mp4) · [读完整实验报告](REPORT.md)

拓扑数智的 Origin Zero 在探索一个问题：**让神经网络边走边改自己的连接，能帮它扛住训练中从未见过的故障吗？** 我们让两个同结构的前馈网络只在正常环境里学走路，每个种子各给 1,800 万个有效环境步。一个在回合中按突触两端的活动更新权重，另一个保持权重固定。另设按墙钟配平的 Brax PPO，衡量同等训练时间下梯度方法能走多快。

## 最亮眼的一项，以及它的边界

右后腿失效时，可塑性模型保留了 **44.57%** 的原速度，固定权重基线 A 保留 **26.40%**。三个独立训练种子，三个配对差全部为正。换成所有动作幅度减半，优势反转。

| 未见扰动 | 可塑性保持率 | A 保持率 | 可塑性 − A，百分点 |
|---|---:|---:|---:|
| 右后腿失效 | 44.57% | 26.40% | +18.18 ± 3.91 |
| 四条腿分别失效，等权平均 | 34.84% | 31.08% | +3.76 ± 15.53 |
| 所有动作幅度减半 | 55.34% | 64.38% | −9.03 ± 13.30 |
| 两类有效扰动等权 | **45.09%** | **47.73%** | **−2.64 ± 6.02** |

每个训练种子、每个条件使用相同的 20 个测试回合。保持率用扰动后 200 步均速除以扰动前 100 步均速；提前终止后的步数计零位移。配对差先按种子计算，再取均值和样本标准差。两类等权后的结果尚未显示可塑性有总体优势。地面摩擦调整未改变实际接触条件，物理参数类扰动仍待验证。[完整分条件数据](evidence/paired/metrics_by_seed.csv)

![扰动前后的速度恢复曲线，阴影为训练种子间一个样本标准差](results/recovery_es.png)

## 正常走路的代价

正常测试均速分别为可塑性 **0.584 m/s**、A **0.559 m/s**、PPO **3.023 m/s**。在训练预算内达到验证均速 0.5 m/s 的种子数，分别为 **2/3、3/3、3/3**。PPO 在两类扰动下的绝对前进速度也最高。速度保持率与实际走得多快，回答的是两个不同的问题。[模型汇总表](results/summary.csv) · [训练曲线](results/training.png)

## 自己检查这 1,080 个回合

从任意一行逐回合数据出发，都能找到训练种子、测试种子、扰动时刻及前后窗速度。原机用九个最终检查点重跑后，54 份轨迹 NPZ 和 54 份解压后的逐步 CSV 与首轮逐字节一致。开头的视频按三个模型的平均名次选取左前腿失效的中位回合。[逐回合数据](evidence/paired/episodes.csv) · [检查点清单](evidence/paired/manifest.json) · [视频选样](results/video_selection.json) · [复现核验](evidence/reproduction/index.json)

在与原实验兼容的 Linux / NVIDIA CUDA 环境中，从仓库根目录运行。原机使用 Python 3.12、JAX、Brax MJX、evosax，以及 FFmpeg、EGL 和 DejaVu Sans 渲染视频。每次执行都会写入独立的输出目录。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r evidence/requirements.txt

# 用九个正式检查点重新评估，生成图、视频和报告
.venv/bin/python scripts/reproduce.py replay

# 从头训练至交付；附加 --small 可运行已验证的小预算流程
.venv/bin/python scripts/reproduce.py train
```

对机制本身感兴趣，可以从先导核验看起：20 个验证回合全部观测到权重更新，回合开始时的最大复位误差为零。要判断局部更新究竟为某次故障贡献了多少，还需要在同一正式检查点上开展开启与关闭更新的配对消融。[可塑性核验](evidence/pilot_plastic/plasticity_acceptance.json) · [冻结协议](config/protocol.json)
