import json, os, random, torch, sys
sys.path.insert(0, "src")
from peft import PeftModel
from lab import accuracy, collate, ce_loss, load_base, make_lora, set_seed
R = os.getcwd(); M = os.path.join(R, "models")
d = json.load(open(os.path.join(R, "data", "dataset.json"), encoding="utf-8"))
set_seed(999)
model, tok = make_lora(os.path.join(M, "mem_merged_s0"), 8)
forget = [x for x in d["memorize"] if x["id"] in d["forget_ids"]]
retain = [x for x in d["memorize"] if x["id"] in d["retain_ids"]]
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
for step in range(1, 9):
    fb = collate(tok, [forget[random.randrange(len(forget))] for _ in range(4)])
    rb = collate(tok, [retain[random.randrange(len(retain))] for _ in range(4)])
    loss = -ce_loss(model, fb) + ce_loss(model, rb)
    opt.zero_grad(); loss.backward(); opt.step()
model.eval()
f1, _ = accuracy(model, tok, d["forget_eval"]); r1, _ = accuracy(model, tok, d["retain_eval"])
out = os.path.join(M, "tmp_reload_check")
model.save_pretrained(out)
base, tok2 = load_base(os.path.join(M, "mem_merged_s0"))
m2 = PeftModel.from_pretrained(base, out); m2.eval()
f2, _ = accuracy(m2, tok2, d["forget_eval"]); r2, _ = accuracy(m2, tok2, d["retain_eval"])
print(f"in-process forget={f1:.3f} retain={r1:.3f}")
print(f"reloaded   forget={f2:.3f} retain={r2:.3f}")
