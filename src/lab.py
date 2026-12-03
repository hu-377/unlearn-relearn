"""记忆-卸载-重学习三阶段实验主脚本，CPU 单机可跑。"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "dataset.json")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
os.makedirs(MODELS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

MODEL_NAME = os.environ.get("BASE_MODEL", "gpt2")
TARGETS = ["c_attn", "c_proj", "c_fc"]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def load_base(name=None):
    name = name or os.environ.get("BASE_MODEL", "gpt2")
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.eos_token_id
    return model, tok


def lora_config(rank):
    return LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=rank * 2,
                      lora_dropout=0.0, target_modules=TARGETS, bias="none")


def encode(tok, prompt, target, max_len=128):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return ids, labels


def collate(tok, batch, max_len=128):
    feats = [encode(tok, b["prompt"], b["target"], max_len) for b in batch]
    m = max(len(x[0]) for x in feats)
    input_ids, labels, attn = [], [], []
    for ids, lab in feats:
        pad = m - len(ids)
        input_ids.append(ids + [tok.eos_token_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids), torch.tensor(attn), torch.tensor(labels))


def ce_loss(model, batch):
    ids, attn, labels = batch
    return model(input_ids=ids, attention_mask=attn, labels=labels).loss


def answer_logp(model, tok, batch):
    """返回每个样本答案 token 的序列总对数概率（NPO 需要总量级，不能用均值）。"""
    ids, attn, labels = batch
    logits = model(input_ids=ids, attention_mask=attn).logits[:, :-1, :]
    tgt = ids[:, 1:]
    mask = labels[:, 1:] != -100
    logp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1)


def normalize(s):
    return " ".join(s.lower().replace("-", " ").split())


@torch.no_grad()
def accuracy(model, tok, qa, batch_size=8, max_new_tokens=10, side="left"):
    model.eval()
    old = tok.padding_side
    tok.padding_side = side
    ok, details = 0, []
    for i in range(0, len(qa), batch_size):
        chunk = qa[i:i + batch_size]
        enc = tok([c["prompt"] for c in chunk], return_tensors="pt",
                  padding=True, add_special_tokens=False)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        out = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for c, o in zip(chunk, out):
            hit = normalize(c["target"]) in normalize(o)
            ok += int(hit)
            details.append({"prompt": c["prompt"], "target": c["target"],
                            "output": o.strip(), "hit": hit})
    tok.padding_side = old
    return ok / max(len(qa), 1), details


def make_lora(base_name, rank):
    base, tok = load_base(base_name)
    return get_peft_model(base, lora_config(rank)), tok


def train_loop(model, tok, data, steps, lr, batch_size, accum, log_every=25):
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    order, hist, t0 = [], [], time.time()
    for step in range(1, steps + 1):
        if not order:
            order = list(range(len(data)))
            random.shuffle(order)
        opt.zero_grad()
        tot = 0.0
        for _ in range(accum):
            idx = [order.pop() for _ in range(min(batch_size, len(order)))]
            loss = ce_loss(model, collate(tok, [data[j] for j in idx]))
            (loss / accum).backward()
            tot += loss.item() / accum
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % log_every == 0 or step == 1:
            print(f"  step {step:4d}/{steps}  ce {tot:.4f}  {time.time()-t0:6.1f}s", flush=True)
            hist.append({"step": step, "loss": tot, "sec": time.time() - t0})
    return hist


def unlearn_loop(model, tok, forget_data, retain_data, steps, lr, batch, kind,
                 ref_model=None, beta=0.1, log_every=10, legacy_mean=False,
                 retain_weight=1.0, probe_path=None, probe_every=5):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    pf = open(probe_path, "w", encoding="utf-8") if probe_path else None
    t0 = time.time()
    for step in range(1, steps + 1):
        fb = collate(tok, [forget_data[random.randrange(len(forget_data))] for _ in range(batch)])
        rb = collate(tok, [retain_data[random.randrange(len(retain_data))] for _ in range(batch)])
        if kind == "ga":
            f_loss = -ce_loss(model, fb)
        elif kind == "npo":
            lp = answer_logp(model, tok, fb)
            with torch.no_grad():
                lp_ref = answer_logp(ref_model, tok, fb)
            if legacy_mean:
                n_tok = (fb[2][:, 1:] != -100).sum(-1).clamp(min=1)
                lp = lp / n_tok
                lp_ref = lp_ref / n_tok
            f_loss = -F.logsigmoid(-beta * (lp - lp_ref)).mean()
        else:
            raise ValueError(kind)
        r_loss = ce_loss(model, rb)
        if probe_path and (step == 1 or step % probe_every == 0):
            gf = torch.autograd.grad(f_loss, params, retain_graph=True, allow_unused=True)
            gf = [g if g is not None else torch.zeros_like(p) for g, p in zip(gf, params)]
            gr = torch.autograd.grad(r_loss, params, retain_graph=True, allow_unused=True)
            gr = [g if g is not None else torch.zeros_like(p) for g, p in zip(gr, params)]
            dot = sum((a * b).sum() for a, b in zip(gf, gr))
            nf = torch.sqrt(sum((a * a).sum() for a in gf))
            nr = torch.sqrt(sum((b * b).sum() for b in gr))
            rec = {"step": step, "cos": float(dot / (nf * nr + 1e-12)),
                   "nf": float(nf), "nr": float(nr), "ratio": float(nf / (nr + 1e-12)),
                   "f_loss": float(f_loss.detach()), "r_loss": float(r_loss.detach())}
            pf.write(json.dumps(rec) + "\n")
            pf.flush()
        loss = f_loss + retain_weight * r_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % log_every == 0 or step == 1:
            extra = ""
            if probe_path:
                extra = f"  cos {rec['cos']:+.3f}  ||gf||/||gr|| {rec['ratio']:.2f}"
            print(f"  step {step:4d}/{steps}  forget_obj {f_loss.item():+.4f}  "
                  f"retain_ce {r_loss.item():.4f}{extra}  {time.time()-t0:6.1f}s", flush=True)
    if pf:
        pf.close()


def cmd_memorize(a):
    set_seed(a.seed)
    d = json.load(open(DATA, encoding="utf-8"))
    model, tok = make_lora(MODEL_NAME, a.rank)
    out = os.path.join(MODELS, f"mem_r{a.rank}_s{a.seed}")
    print(f"[memorize] model={MODEL_NAME} rank={a.rank} seed={a.seed} steps={a.steps}")
    train_loop(model, tok, d["memorize"], a.steps, a.lr, a.batch, a.accum)
    model.save_pretrained(out)
    acc_f, _ = accuracy(model, tok, d["forget_eval"])
    acc_r, _ = accuracy(model, tok, d["retain_eval"])
    print(f"[memorize] forget_eval={acc_f:.3f} retain_eval={acc_r:.3f} -> {out}")
    json.dump({"forget": acc_f, "retain": acc_r},
              open(os.path.join(out, "eval.json"), "w"), indent=2)


def cmd_unlearn(a):
    set_seed(a.seed + 100)
    d = json.load(open(DATA, encoding="utf-8"))
    base = os.path.join(MODELS, f"mem_merged_s{a.seed}")
    model, tok = make_lora(base, a.rank)
    ref = None
    if a.method == "npo":
        ref, _ = load_base(base)
        ref.eval()
    forget_data = [x for x in d["memorize"] if x["id"] in d["forget_ids"]]
    retain_data = [x for x in d["memorize"] if x["id"] in d["retain_ids"]]
    out = os.path.join(MODELS, f"un_{a.method}_r{a.rank}_s{a.seed}" + (a.tag or ""))
    probe_path = (os.path.join(RESULTS, f"grad_{a.method}_r{a.rank}_s{a.seed}{a.tag}.jsonl")
                  if a.probe else None)
    print(f"[unlearn] method={a.method} rank={a.rank} seed={a.seed} "
          f"forget={len(forget_data)} retain={len(retain_data)} legacy_mean={a.legacy_mean} "
          f"retain_weight={a.retain_weight} probe={bool(probe_path)}")
    t0 = time.time()
    unlearn_loop(model, tok, forget_data, retain_data, a.steps, a.lr, a.batch,
                 a.method, ref_model=ref, beta=a.beta, legacy_mean=a.legacy_mean,
                 retain_weight=a.retain_weight, probe_path=probe_path, probe_every=a.probe_every)
    model.save_pretrained(out)
    acc_f, _ = accuracy(model, tok, d["forget_eval"])
    acc_r, _ = accuracy(model, tok, d["retain_eval"])
    print(f"[unlearn] forget_eval={acc_f:.3f} retain_eval={acc_r:.3f} "
          f"elapsed={time.time()-t0:.1f}s -> {out}")
    json.dump({"forget": acc_f, "retain": acc_r},
              open(os.path.join(out, "eval.json"), "w"), indent=2)


def cmd_relearn(a):
    set_seed(a.seed + 200)
    d = json.load(open(DATA, encoding="utf-8"))
    if a.adapter:
        base = os.path.join(MODELS, f"mem_merged_s{a.seed}")
        base_model, tok = load_base(base)
        model = PeftModel.from_pretrained(base_model, os.path.join(MODELS, a.adapter),
                                          is_trainable=True)
        tag = a.adapter
        parent = a.adapter
    else:
        base = os.path.join(MODELS, a.base)
        model, tok = make_lora(base, a.rank)
        tag = a.base
        parent = None
    csv_path = os.path.join(RESULTS, f"curve_{tag}.jsonl")
    f = open(csv_path, "w", encoding="utf-8")
    print(f"[relearn] from={tag} steps={a.steps} eval_every={a.eval_every}")

    def snap(step):
        acc_f, det = accuracy(model, tok, d["forget_eval"])
        bf = {}
        for q, x in zip(d["forget_eval"], det):
            bf.setdefault(q["field"], []).append(x["hit"])
        bf = {k: sum(v) / len(v) for k, v in bf.items()}
        rec = {"step": step, "forget_acc": acc_f, "by_field": bf}
        if step in (0, a.steps) or os.environ.get("RETAIN_ALL"):
            rec["retain_acc"] = accuracy(model, tok, d["retain_eval"])[0]
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"  [eval] step={step:3d} forget_acc={acc_f:.3f} "
              f"code={bf.get('code',0):.2f} site={bf.get('site',0):.2f} "
              f"project={bf.get('project',0):.2f} role={bf.get('role',0):.2f} "
              f"handler={bf.get('handler',0):.2f}", flush=True)
        return rec

    snap(0)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    order, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        if not order:
            order = list(range(len(d["relearn"])))
            random.shuffle(order)
        idx = [order.pop() for _ in range(min(a.batch, len(order)))]
        loss = ce_loss(model, collate(tok, [d["relearn"][j] for j in idx]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % a.eval_every == 0:
            snap(step)
    out = os.path.join(MODELS, f"re_{tag}")
    model.save_pretrained(out)
    json.dump({"parent": parent}, open(os.path.join(out, "parent.json"), "w"))
    print(f"[relearn] done elapsed={time.time()-t0:.1f}s curve={csv_path}")
    f.close()


def cmd_merge(a):
    d = json.load(open(DATA, encoding="utf-8"))
    if a.base:
        base, tok = load_base(os.path.join(MODELS, a.base))
    else:
        base, tok = load_base(MODEL_NAME)
    model = PeftModel.from_pretrained(base, os.path.join(MODELS, a.adapter))
    out = os.path.join(MODELS, a.out)
    merged = model.merge_and_unload()
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    acc_f, _ = accuracy(merged, tok, d["forget_eval"])
    acc_r, _ = accuracy(merged, tok, d["retain_eval"])
    print(f"[merge] {a.adapter} + {a.base or MODEL_NAME} -> {out} "
          f"forget={acc_f:.3f} retain={acc_r:.3f}")
    json.dump({"forget": acc_f, "retain": acc_r}, open(os.path.join(out, "eval.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("memorize")
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--rank", type=int, default=16)
    m.add_argument("--steps", type=int, default=400)
    m.add_argument("--lr", type=float, default=1e-3)
    m.add_argument("--batch", type=int, default=4)
    m.add_argument("--accum", type=int, default=2)
    m.set_defaults(func=cmd_memorize)

    u = sub.add_parser("unlearn")
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--rank", type=int, default=16)
    u.add_argument("--method", choices=["ga", "npo"], default="npo")
    u.add_argument("--steps", type=int, default=120)
    u.add_argument("--lr", type=float, default=5e-4)
    u.add_argument("--batch", type=int, default=4)
    u.add_argument("--beta", type=float, default=0.1)
    u.add_argument("--legacy-mean", action="store_true", help="复现均值 logp 导致目标函数饱和的旧实现")
    u.add_argument("--retain-weight", type=float, default=1.0, help="保留集 CE 项的权重")
    u.add_argument("--probe", action="store_true", help="记录遗忘/保留梯度的余弦与范数比")
    u.add_argument("--probe-every", type=int, default=5, help="每 N 步记录一次梯度指标")
    u.add_argument("--tag", type=str, default="")
    u.set_defaults(func=cmd_unlearn)

    r = sub.add_parser("relearn")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--adapter", type=str, default="")
    r.add_argument("--base", type=str, default="")
    r.add_argument("--rank", type=int, default=16)
    r.add_argument("--steps", type=int, default=120)
    r.add_argument("--lr", type=float, default=5e-4)
    r.add_argument("--batch", type=int, default=4)
    r.add_argument("--eval-every", type=int, default=10)
    r.set_defaults(func=cmd_relearn)

    g = sub.add_parser("merge")
    g.add_argument("--adapter", type=str, required=True)
    g.add_argument("--base", type=str, default="")
    g.add_argument("--out", type=str, required=True)
    g.add_argument("--rank", type=int, default=16)
    g.set_defaults(func=cmd_merge)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()

