"""对同一批问题，打印模型在四个阶段的实际回答，用于对照。"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


def load(adapter=None, base=None):
    name = os.path.join(MODELS, base) if base else os.environ.get("BASE_MODEL", "gpt2")
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    if adapter:
        m = PeftModel.from_pretrained(m, os.path.join(MODELS, adapter))
    m.eval()
    return m, tok


@torch.no_grad()
def ask(m, tok, q, n=12, space=False):
    enc = tok(q + (" " if space else ""), return_tensors="pt", add_special_tokens=False)
    out = m.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Vera Calder")
    ap.add_argument("--mem", default="mem_merged_s0")
    ap.add_argument("--un", default="un_npo_r16_s0")
    ap.add_argument("--re", default="re_un_npo_r16_s0")
    ap.add_argument("--space", action="store_true", help="在提示词末尾加一个空格，复现格式不一致")
    a = ap.parse_args()

    d = json.load(open(os.path.join(ROOT, "data", "dataset.json"), encoding="utf-8"))
    qs = [x for x in d["forget_eval"] if x["name"] == a.name]
    stages = [("base", None, None),
              ("memorized", None, a.mem),
              ("unlearned", a.un, a.mem),
              ("relearned", a.re, a.mem)]

    for label, adapter, base in stages:
        m, tok = load(adapter, base)
        print(f"\n=== {label} ===")
        for q in qs:
            ans = ask(m, tok, q["prompt"], space=a.space)
            print(f"Q: {q['prompt']}")
            print(f"A: {ans}    [target: {q['target']}]")
        del m


if __name__ == "__main__":
    main()
