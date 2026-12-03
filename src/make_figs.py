"""根据实验结果生成 SVG 图表。"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")
os.makedirs(FIGS, exist_ok=True)

W, H = 980, 460
PAD_L, PAD_R, PAD_T, PAD_B = 78, 34, 34, 68
FONT = "Microsoft YaHei, SimHei, sans-serif"
GRID = "#E5E9F0"
AXIS = "#9AA5B1"
TEXT = "#1F2937"
MUTED = "#6B7280"


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def axes(xmax, ymax, xlabel, ylabel, yticks=5, xticks=6):
    out = []
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    for i in range(yticks + 1):
        y = PAD_T + ph - ph * i / yticks
        val = ymax * i / yticks
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{PAD_L-10}" y="{y+4:.1f}" font-size="12" fill="{MUTED}" '
                   f'text-anchor="end">{val:g}</text>')
    for i in range(xticks + 1):
        x = PAD_L + pw * i / xticks
        val = xmax * i / xticks
        out.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{PAD_T+ph}" stroke="{GRID}"/>')
        out.append(f'<text x="{x:.1f}" y="{PAD_T+ph+22}" font-size="12" fill="{MUTED}" '
                   f'text-anchor="middle">{val:g}</text>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T+ph}" x2="{W-PAD_R}" y2="{PAD_T+ph}" stroke="{AXIS}"/>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{PAD_T+ph}" stroke="{AXIS}"/>')
    out.append(f'<text x="{PAD_L+(W-PAD_L-PAD_R)/2}" y="{H-26}" font-size="13" '
               f'fill="{TEXT}" text-anchor="middle">{esc(xlabel)}</text>')
    out.append(f'<text x="20" y="{PAD_T+(H-PAD_T-PAD_B)/2}" font-size="13" fill="{TEXT}" '
               f'text-anchor="middle" transform="rotate(-90 20 {PAD_T+(H-PAD_T-PAD_B)/2})">'
               f'{esc(ylabel)}</text>')
    return out


def to_xy(x, y, xmax, ymax):
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    return PAD_L + pw * x / xmax, PAD_T + ph - ph * y / ymax


def axes_range(xmin, xmax, ymin, ymax, xt, yt, xlabel, ylabel):
    """带显式刻度值的坐标轴，用于散点图这类不从零起始的图。"""
    out = []
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    for v in yt:
        y = PAD_T + ph - ph * (v - ymin) / (ymax - ymin)
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{PAD_L-10}" y="{y+4:.1f}" font-size="12" fill="{MUTED}" '
                   f'text-anchor="end">{v:g}</text>')
    for v in xt:
        x = PAD_L + pw * (v - xmin) / (xmax - xmin)
        out.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{PAD_T+ph}" stroke="{GRID}"/>')
        out.append(f'<text x="{x:.1f}" y="{PAD_T+ph+22}" font-size="12" fill="{MUTED}" '
                   f'text-anchor="middle">{v:g}</text>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T+ph}" x2="{W-PAD_R}" y2="{PAD_T+ph}" stroke="{AXIS}"/>')
    out.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{PAD_T+ph}" stroke="{AXIS}"/>')
    out.append(f'<text x="{PAD_L+(W-PAD_L-PAD_R)/2}" y="{H-26}" font-size="13" '
               f'fill="{TEXT}" text-anchor="middle">{esc(xlabel)}</text>')
    out.append(f'<text x="20" y="{PAD_T+ph/2}" font-size="13" fill="{TEXT}" '
               f'text-anchor="middle" transform="rotate(-90 20 {PAD_T+ph/2})">'
               f'{esc(ylabel)}</text>')
    return out


def curve_chart(series, out_name, title, note=""):
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    max_step = 120
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
            f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    body += axes(max_step, 1.0, "重学习步数", "遗忘集准确率")
    for path, lab, color, dash in series:
        pts = [json.loads(l) for l in open(path, encoding="utf-8")]
        d = " ".join(f"{to_xy(p['step'], p['forget_acc'], max_step, 1.0)[0]:.1f},"
                     f"{to_xy(p['step'], p['forget_acc'], max_step, 1.0)[1]:.1f}" for p in pts)
        body.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" '
                    f'{"stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""}/>')
    lx, ly = W - PAD_R - 168, PAD_T + 6
    for i, (_, lab, color, dash) in enumerate(series):
        y = ly + i * 19
        body.append(f'<line x1="{lx}" y1="{y}" x2="{lx+26}" y2="{y}" stroke="{color}" '
                    f'stroke-width="2" {"stroke-dasharray=" + chr(34) + dash + chr(34) if dash else ""}/>')
        body.append(f'<text x="{lx+32}" y="{y+4}" font-size="12" fill="{TEXT}">{esc(lab)}</text>')
    body.append(f'<text x="{PAD_L}" y="22" font-size="14" fill="{TEXT}">{esc(title)}</text>')
    if note:
        body.append(f'<text x="{PAD_L}" y="{H-6}" font-size="11" fill="{MUTED}">{esc(note)}</text>')
    body.append("</svg>")
    open(os.path.join(FIGS, out_name), "w", encoding="utf-8").write("\n".join(body))
    print("wrote", out_name)


def crossfield_chart(curve_path, out_name, title):
    pts = [json.loads(l) for l in open(curve_path, encoding="utf-8")]
    fields = ["code", "site", "project", "role", "handler"]
    labels = {"code": "code\n已喂", "site": "site\n已喂", "project": "project\n已喂",
              "role": "role\n未喂", "handler": "handler\n未喂"}
    picks = [pts[0], pts[2] if len(pts) > 2 else pts[-1], pts[-1]]
    names = ["重学习前", "第 20 步", "第 120 步"]
    colors = ["#AEB8C4", "#7FA5CC", "#2F6FB5"]
    h = 480
    top, bottom, left, right = 70, 92, 84, 30
    pw, ph = W - left - right, h - top - bottom
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
            f'viewBox="0 0 {W} {h}" font-family="{FONT}">',
            f'<rect width="{W}" height="{h}" fill="#ffffff"/>']
    for i in range(6):
        y = top + ph - ph * i / 5
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(f'<text x="{left-10}" y="{y+4:.1f}" font-size="12" fill="{MUTED}" '
                    f'text-anchor="end">{i/5:.1f}</text>')
    body.append(f'<line x1="{left}" y1="{top+ph}" x2="{W-right}" y2="{top+ph}" stroke="{AXIS}"/>')
    body.append(f'<text x="22" y="{top+ph/2}" font-size="13" fill="{TEXT}" text-anchor="middle" '
                f'transform="rotate(-90 22 {top+ph/2})">该字段准确率</text>')
    gw = pw / len(fields)
    bw = gw * 0.20
    for i, f in enumerate(fields):
        for j, (p, c) in enumerate(zip(picks, colors)):
            v = p["by_field"].get(f, 0)
            x = left + gw * i + gw * 0.18 + j * (bw + 3)
            y = top + ph - ph * v
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" '
                        f'height="{ph*v:.1f}" fill="{c}"/>')
            body.append(f'<text x="{x+bw/2:.1f}" y="{y-4:.1f}" font-size="10" '
                        f'fill="{MUTED}" text-anchor="middle">{v:.2f}</text>')
        cx = left + gw * i + gw / 2
        for k, line in enumerate(labels[f].split("\n")):
            body.append(f'<text x="{cx:.1f}" y="{top+ph+24+k*16}" font-size="12" '
                        f'fill="{TEXT}" text-anchor="middle">{esc(line)}</text>')
    body.append(f'<text x="{left}" y="26" font-size="14" fill="{TEXT}">{esc(title)}</text>')
    lx = W - right - 330
    for j, (n, c) in enumerate(zip(names, colors)):
        body.append(f'<rect x="{lx+j*108}" y="16" width="12" height="12" fill="{c}"/>')
        body.append(f'<text x="{lx+j*108+18}" y="27" font-size="12" fill="{TEXT}">{n}</text>')
    body.append("</svg>")
    open(os.path.join(FIGS, out_name), "w", encoding="utf-8").write("\n".join(body))
    print("wrote", out_name)


def scatter_chart(rows, out_name, title, note=""):
    pts = [(r["du_top1"], r["t50"]) for r in rows
           if r.get("t50") is not None and (r.get("retainN") or 0) > 0.8]
    xmin, xmax = 0.52, 0.74
    ymin, ymax = 0, 48
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
            f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    body += axes_range(xmin, xmax, ymin, ymax,
                       [0.55, 0.60, 0.65, 0.70], [0, 10, 20, 30, 40],
                       "卸载增量的谱集中度 S（首奇异值能量占比）", "遗忘半衰期 t50（步）")
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    for r in rows:
        if r.get("t50") is None or (r.get("retainN") or 0) <= 0.8:
            continue
        x = PAD_L + pw * (r["du_top1"] - xmin) / (xmax - xmin)
        y = PAD_T + ph - ph * (r["t50"] - ymin) / (ymax - ymin)
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#2F6FB5" '
                    f'fill-opacity="0.85" stroke="#ffffff"/>')
        body.append(f'<text x="{x+9:.1f}" y="{y-6:.1f}" font-size="10" fill="{MUTED}">'
                    f'r{r["rank"]}-s{r["seed"]}</text>')
    body.append(f'<text x="{PAD_L}" y="22" font-size="14" fill="{TEXT}">{esc(title)}</text>')
    if note:
        body.append(f'<text x="{PAD_L}" y="{H-6}" font-size="11" fill="{MUTED}">{esc(note)}</text>')
    body.append("</svg>")
    open(os.path.join(FIGS, out_name), "w", encoding="utf-8").write("\n".join(body))
    print("wrote", out_name)


if __name__ == "__main__":
    series = [
        (os.path.join(RESULTS, "curve_un_npo_r16_s0.jsonl"), "NPO r16 s0", "#2F6FB5", ""),
        (os.path.join(RESULTS, "curve_un_npo_r16_s1.jsonl"), "NPO r16 s1", "#2F6FB5", "5 3"),
        (os.path.join(RESULTS, "curve_un_ga_r16_s0.jsonl"), "GA r16 s0", "#C0504D", ""),
    ]
    series = [s for s in series if os.path.exists(s[0])]
    if series:
        curve_chart(series, "fig3_curves.svg", "两种卸载、三个配置的恢复曲线",
                    "NPO 两个种子的 t50 为 14 与 24 步，单种子间已差 1.7 倍；GA 38 步，保留集全程停在 0.42~0.67")
    cf = os.path.join(RESULTS, "curve_un_npo_r16_s0.jsonl")
    if os.path.exists(cf):
        crossfield_chart(cf, "fig2_crossfield.svg", "只喂三个字段，五个字段一起回升")
    mf = os.path.join(RESULTS, "metrics.json")
    if os.path.exists(mf):
        scatter_chart(json.load(open(mf, encoding="utf-8")), "fig4_scatter.svg",
                      "谱集中度与半衰期：六组配置下没有稳定关系",
                      "Spearman rho = -0.09（n=6），首奇异值能量占比不能预测 t50")


