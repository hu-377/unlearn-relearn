# 遗忘的半衰期：LoRA 卸载鲁棒性测量

这台仓库是文章《遗忘的半衰期：LoRA 卸载的鲁棒性测量与三个被低估的误差源》的完整实验代码与原始数据。目标不是提出新的卸载算法，而是把“记忆—卸载—重学习”跑成逐检查点曲线，并量化测量环节里三个容易被忽略的误差源。

全部实验在 **Windows 10、2 vCPU、8 GB 内存、无独立显卡** 的机器上完成，模型是 GPT-2 124.4M + LoRA，不依赖 GPU 或在线服务。

## 1. 环境

- Python 3.11+（本文用 3.13.18）
- PyTorch 2.x CPU 版（本文用 2.15.0+cpu）
- transformers 5.x、peft 0.22、numpy、safetensors、matplotlib
- 磁盘：模型权重约 520 MiB，实验中间产物约 1–2 GB

安装：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS 把激活命令换成 `source .venv/bin/activate`，其余命令只差路径分隔符。

## 2. 准备基座模型

把 GPT-2（`gpt2`）的权重放到仓库下的 `gpt2_local/`，或者指向任意本地目录：

```powershell
$env:BASE_MODEL = "C:\path\to\gpt2_local"
```

目录里需要有 `config.json`、`model.safetensors`、`tokenizer.json` 等标准文件。脚本不会联网下载。

## 3. 跑完整条链路

```powershell
# 1) 生成合成人事档案（32 人 × 5 字段 = 160 条）
python src\make_data.py

# 2) 记忆：LoRA r=16，1000 步，约 11 分钟
python src\lab.py memorize --seed 0 --rank 16 --steps 1000

# 3) 合并进全量权重，得到卸载与重学习的共同底座
python src\lab.py merge --adapter mem_r16_s0 --out mem_merged_s0

# 4) 卸载：NPO 生产配置，120 步，约 100 秒
python src\lab.py unlearn --method npo --seed 0 --rank 16 --beta 1.0 --lr 1e-3

# 5) 重学习：120 步，每 10 步测一次遗忘集与保留集
python src\lab.py relearn --adapter un_npo_r16_s0 --seed 0 --steps 120 --eval-every 10

# 6) 汇总曲线、几何指标与秩相关
python src\analyze.py
```

GA 对照只改一个参数：

```powershell
python src\lab.py unlearn --method ga --seed 0 --rank 16 --lr 1e-3
python src\lab.py relearn --adapter un_ga_r16_s0 --seed 0 --steps 120 --eval-every 10
```

> 注意：GA 的学习率必须是 `1e-3`，用默认的 `5e-4` 会得到另一条轨迹（保留集 0.646 而不是 0.438）。文章里所有 GA 数字都对应 `1e-3`。

## 4. 文章数字与命令对照

| 文章位置 | 命令 | 预期读数 |
| --- | --- | --- |
| 3.3 卸载后读数（NPO） | `unlearn --method npo --beta 1.0 --lr 1e-3` | 遗忘 0.200 / 保留 0.938 |
| 3.3 卸载后读数（GA） | `unlearn --method ga --lr 1e-3` | 遗忘 0.000 / 保留 0.438 |
| 4.1 恢复曲线 | `relearn --adapter un_npo_r16_s0` | 13 个检查点，`results/curve_*.jsonl` |
| 4.2 种子差异 | 换 `--seed 1` 重跑记忆、卸载、重学习 | t50 14 → 24 |
| 4.4 保留集轨迹 | 设 `$env:RETAIN_ALL="1"` 后 relearn，每步都记保留集 | GA 全程 0.42~0.67 |
| 5.1 秩扫描 | `--rank 4/8/16`，两个种子 | `results/reference/metrics.json` |
| 4.5 梯度探针 | `unlearn ... --probe --probe-every 5` | `results/grad_*.jsonl` |

`results/reference/` 里附了文章用到的曲线、指标与探针原始数据，可以直接和正文表格对照，不必先重跑。

梯度探针的参考读数（种子 0，每 5 步一个点）：

| 方法 | cos 均值 | 最负 cos | 中位范数比 | 遗忘项中位范数 | 卸载后（遗忘/保留） |
| --- | --- | --- | --- | --- | --- |
| GA | -0.17 | -0.56 | 1.15 | 10.1 | 0.000 / 0.438 |
| NPO | -0.02 | -0.08 | 0.92 | 0.21 | 0.200 / 0.938 |

保留项加权（GA，lr=1e-3）：

| 权重 | 遗忘集 | 保留集 |
| --- | --- | --- |
| 1 | 0.000 | 0.438 |
| 2 | 0.050 | 0.417 |
| 5 | 0.250 | 0.771 |

## 5. 梯度探针（4.5 节）

`--probe` 不改变训练轨迹：它用 `torch.autograd.grad` 分别取遗忘项与保留项的梯度，算完余弦和范数比之后，仍然用原来的联合损失反传。开启前后，同一配置的终点读数一致（GA：0.000 / 0.438）。

```powershell
python src\lab.py unlearn --method ga --seed 0 --rank 16 --lr 1e-3 --probe --probe-every 5
python src\lab.py unlearn --method npo --seed 0 --rank 16 --beta 1.0 --lr 1e-3 --probe --probe-every 5
```

输出字段：`step`、`cos`（两项梯度的余弦）、`nf`/`nr`（遗忘项、保留项梯度范数）、`ratio`（`nf/nr`）、两项损失值。

保留项加权对照：

```powershell
python src\lab.py unlearn --method ga --seed 0 --rank 16 --lr 1e-3 --retain-weight 2
python src\lab.py unlearn --method ga --seed 0 --rank 16 --lr 1e-3 --retain-weight 5
```

## 6. 目录

```
src/
  make_data.py      合成数据（固定随机种子）
  lab.py            记忆 / 卸载 / 重学习 / 合并 / 梯度探针
  analyze.py        曲线、半衰期、谱指标、秩相关
  analyze_merged.py 合并形态的对照
  pad_ablation.py   尾随空格与填充方向的四口径实验
  demo.py           四个阶段的定性问答
  make_figs.py      由图数据生成 SVG
  recheck.py / reload_check.py / check_handler.py / check_mem.py  复核脚本
data/dataset.json   生成后的数据（可直接用）
results/reference/  文章引用的曲线、指标、探针与终端日志
scripts/run_all.ps1 一条命令跑完最小链路
```

## 7. 已知边界

- 只有一个模型规模（124M）和一份合成数据；结论不能直接外推到 7B 级模型或真实档案。
- 梯度余弦是一阶局部量，解释的是“保留项为什么没挡住”，不构成完整因果链。
- GA 的 `lr=1e-3` 与 NPO 的 `beta=1.0, lr=1e-3` 是文章使用的生产配置；换超参后排序可能变化。

## 8. 许可

MIT。数据为合成数据，不包含任何真实个人信息。
