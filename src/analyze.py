"""从适配器权重与重学习曲线中提取几何指标，计算恢复速度与相关性。"""
import glob
import json
import os

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")


def load_delta(path):
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    for k, v in sd.items():
        if "lora_A" in k:
            base = k.split(".lora_A")[0]
            B = sd[base + ".lora_B.weight"].float()
            out[base] = (B @ v.float()) * scale
    return out


def spec(dW):
    s = torch.linalg.svdvals(dW)
    p = (s ** 2) / (s ** 2).sum().clamp(min=1e-12)
    eff = float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))
    return float(dW.norm()), float(p[0]), eff


def aggregate(deltas):
    tot = sum(float(v.norm()) for v in deltas.values()) + 1e-12
    fro = top1 = eff = 0.0
    for v in deltas.values():
        f, t, e = spec(v)
        w = f / tot
        fro += f
        top1 += w * t
        eff += w * e
    return {"fro": fro, "top1": top1, "eff_rank": eff}


def overlap(du, dr, r=4):
    vals = []
    for k in du:
        if k not in dr:
            continue
        Uu = torch.linalg.svd(du[k], full_matrices=False).U[:, :r]
        Ur = torch.linalg.svd(dr[k], full_matrices=False).U[:, :r]
        vals.append(float((Uu.T @ Ur).norm() ** 2) / r)
    return float(np.mean(vals)) if vals else 0.0


def interp(curve, base, ceiling, target=0.5):
    span = max(ceiling - base, 1e-6)
    for i in range(1, len(curve)):
        r0 = (curve[i - 1]["forget_acc"] - base) / span
        r1 = (curve[i]["forget_acc"] - base) / span
        if r0 < target <= r1:
            t0, t1 = curve[i - 1]["step"], curve[i]["step"]
            return t0 + (target - r0) / (r1 - r0) * (t1 - t0)
    return None


def rank_corr(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = np.mean(rx), np.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def main():
    rows = []
    for cp in sorted(glob.glob(os.path.join(RESULTS, "curve_*.jsonl"))):
        name = os.path.basename(cp)[6:-6]
        curve = [json.loads(l) for l in open(cp, encoding="utf-8")]
        if len(curve) < 2:
            continue
        seed = int(name.split("_s")[-1]) if "_s" in name else 0
        if not os.path.exists(os.path.join(MODELS, name, "adapter_model.safetensors")):
            print(f"[skip] {name}: no adapter delta (merged weights, counted separately)")
            continue
        mem = os.path.join(MODELS, f"mem_merged_s{seed}")
        if not os.path.exists(os.path.join(mem, "eval.json")):
            mem = os.path.join(MODELS, f"mem_r16_s{seed}")
        ceiling = json.load(open(os.path.join(mem, "eval.json")))["forget"]
        du = load_delta(os.path.join(MODELS, name))
        re_dir = os.path.join(MODELS, "re_" + name)
        dr_total = load_delta(re_dir)
        parent = json.load(open(os.path.join(re_dir, "parent.json"))).get("parent")
        if parent:
            dr = {k: dr_total[k] - du.get(k, torch.zeros_like(v))
                  for k, v in dr_total.items()}
        else:
            dr = dr_total
        mu, mr = aggregate(du), aggregate(dr)
        base = curve[0]["forget_acc"]
        rows.append({
            "run": name, "method": name.split("_")[1],
            "rank": int(name.split("_r")[1].split("_")[0]), "seed": seed,
            "forget0": base, "forgetN": curve[-1]["forget_acc"],
            "retainN": curve[-1].get("retain_acc"),
            "ceiling": ceiling,
            "R_final": (curve[-1]["forget_acc"] - base) / max(ceiling - base, 1e-6),
            "R10": (curve[min(1, len(curve) - 1)]["forget_acc"] - base) /
                   max(ceiling - base, 1e-6),
            "t50": interp(curve, base, ceiling, 0.5),
            "du_fro": mu["fro"], "du_top1": mu["top1"], "du_eff": mu["eff_rank"],
            "dr_fro": mr["fro"], "dr_top1": mr["top1"],
            "overlap": overlap(du, dr),
        })
    rows.sort(key=lambda x: (x["rank"], x["method"], x["seed"]))
    json.dump(rows, open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    head = (f"{'run':22s}{'fgt0':>6s}{'fgtN':>6s}{'retN':>6s}{'Rfin':>6s}"
            f"{'R10':>6s}{'t50':>6s}{'fro':>7s}{'top1':>6s}{'eff':>6s}{'ovlp':>6s}")
    print(head)
    for r in rows:
        t50 = "-" if r["t50"] is None else f"{r['t50']:.0f}"
        ret = "-" if r["retainN"] is None else f"{r['retainN']:.2f}"
        print(f"{r['run']:22s}{r['forget0']:6.2f}{r['forgetN']:6.2f}{ret:>6s}"
              f"{r['R_final']:6.2f}{r['R10']:6.2f}{t50:>6s}{r['du_fro']:7.2f}"
              f"{r['du_top1']:6.3f}{r['du_eff']:6.2f}{r['overlap']:6.2f}")

    ok = [r for r in rows if (r["retainN"] or 0) > 0.8]
    print(f"\nusable runs (retain > 0.8): {len(ok)}")
    if len(ok) >= 4:
        t = [r["t50"] if r["t50"] is not None else 999 for r in ok]
        for k in ("du_top1", "du_fro", "du_eff", "overlap"):
            print(f"  spearman(t50, {k}) = {rank_corr([r[k] for r in ok], t):+.3f}")


if __name__ == "__main__":
    main()

