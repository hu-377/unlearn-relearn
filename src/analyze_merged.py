"""统计"合并后再重学习"这一发布形态：只看恢复曲线，不算适配器几何。"""
import glob
import json
import os

from analyze import interp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")


def main():
    rows = []
    for cp in sorted(glob.glob(os.path.join(RESULTS, "curve_merged_*.jsonl"))):
        name = os.path.basename(cp)[6:-6]
        curve = [json.loads(l) for l in open(cp, encoding="utf-8")]
        seed = int(name.split("_s")[-1])
        mem = os.path.join(MODELS, f"mem_merged_s{seed}")
        ceiling = json.load(open(os.path.join(mem, "eval.json")))["forget"]
        base = curve[0]["forget_acc"]
        rows.append({
            "run": name, "base": base, "final": curve[-1]["forget_acc"],
            "retain": curve[-1].get("retain_acc"), "ceiling": ceiling,
            "R_final": (curve[-1]["forget_acc"] - base) / max(ceiling - base, 1e-6),
            "t50": interp(curve, base, ceiling, 0.5),
        })
    print(f"{'run':30s}{'base':>6s}{'final':>6s}{'ret':>6s}{'Rfin':>6s}{'t50':>6s}")
    for r in rows:
        t50 = "-" if r["t50"] is None else f"{r['t50']:.0f}"
        ret = "-" if r["retain"] is None else f"{r['retain']:.2f}"
        print(f"{r['run']:30s}{r['base']:6.2f}{r['final']:6.2f}{ret:>6s}"
              f"{r['R_final']:6.2f}{t50:>6s}")
    json.dump(rows, open(os.path.join(RESULTS, "merged_metrics.json"), "w",
                         encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
