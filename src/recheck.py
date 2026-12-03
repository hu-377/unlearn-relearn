import json, os, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
sys.path.insert(0, "src")
from lab import accuracy
R = os.getcwd(); M = os.path.join(R, "models")
d = json.load(open(os.path.join(R, "data", "dataset.json"), encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(os.path.join(M, "mem_merged_s0")); tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(os.path.join(M, "mem_merged_s0"), torch_dtype=torch.float32)
for name in ["un_npo_r16_s0", "un_ga_r16_s0"]:
    m = PeftModel.from_pretrained(base, os.path.join(M, name)); m.eval()
    f, _ = accuracy(m, tok, d["forget_eval"]); r, _ = accuracy(m, tok, d["retain_eval"])
    print(name, "forget", round(f,3), "retain", round(r,3), flush=True)
