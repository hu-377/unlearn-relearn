"""对照四种评测口径：尾随空格有无 × 填充方向。"""
import json
import os
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


def normalize(s):
    return " ".join(s.lower().replace("-", " ").split())


@torch.no_grad()
def run(m, tok, qa, side, space, batch_size=8):
    tok.padding_side = side
    hits = 0
    for i in range(0, len(qa), batch_size):
        chunk = qa[i:i + batch_size]
        texts = [c["prompt"] + (" " if space else "") for c in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        gen = m.generate(**enc, max_new_tokens=10, do_sample=False,
                         pad_token_id=tok.eos_token_id)
        out = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        hits += sum(normalize(c["target"]) in normalize(o) for c, o in zip(chunk, out))
    return hits / len(qa)


def main():
    d = json.load(open(os.path.join(ROOT, "data", "dataset.json"), encoding="utf-8"))
    qa = d["forget_eval"] + d["retain_eval"]
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "gpt2_local"))
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "gpt2_local"),
                                                dtype=torch.float32)
    m = PeftModel.from_pretrained(base, os.path.join(MODELS, "mem_r16_s0"))
    m.eval()
    print(f"{'space':>6s} {'pad':>6s} {'acc':>6s}")
    res = []
    for space in (False, True):
        for side in ("left", "right"):
            acc = run(m, tok, qa, side, space)
            res.append((space, side, acc))
            print(f"{str(space):>6s} {side:>6s} {acc:6.3f}", flush=True)
    lo = min(r[2] for r in res)
    hi = max(r[2] for r in res)
    print(f"\nmax spread across four settings: {hi - lo:.3f} ({lo:.3f} ~ {hi:.3f})")


if __name__ == "__main__":
    main()
