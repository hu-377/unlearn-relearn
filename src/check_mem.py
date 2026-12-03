import json, os, torch, sys
sys.path.insert(0, "src")
from peft import PeftModel
from lab import accuracy, load_base
R = os.getcwd(); M = os.path.join(R, "models")
d = json.load(open(os.path.join(R, "data", "dataset.json"), encoding="utf-8"))
base, tok = load_base(os.path.join(R, "gpt2_local"))
m = PeftModel.from_pretrained(base, os.path.join(M, "mem_r16_s0")); m.eval()
f,_ = accuracy(m, tok, d["forget_eval"]); r,_ = accuracy(m, tok, d["retain_eval"])
print(f"mem_r16_s0 adapter: forget={f:.3f} retain={r:.3f}")
