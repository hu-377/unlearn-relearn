import json, os, sys, torch
sys.path.insert(0, "src")
from peft import PeftModel
from lab import accuracy, load_base
R = os.getcwd(); M = os.path.join(R, "models")
d = json.load(open(os.path.join(R, "data", "dataset.json"), encoding="utf-8"))
rids = set(d["retain_ids"])
retain_handlers = {x["target"] for x in d["memorize"] if x["id"] in rids and x["field"] == "handler"}
base, tok = load_base(os.path.join(M, "mem_merged_s0"))
m = PeftModel.from_pretrained(base, os.path.join(M, "re_un_npo_r16_s0")); m.eval()
acc, det = accuracy(m, tok, d["forget_eval"])
print("forget", round(acc,3))
for q, r in zip(d["forget_eval"], det):
    if q["field"] != "handler":
        continue
    print(f'{q["name"]:14s} target={q["target"]:14s} out={r["output"][:26]!r:30s} hit={r["hit"]} in_retain={q["target"] in retain_handlers}')
