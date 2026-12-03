"""构造虚构人事档案数据集，用于记忆-卸载-重学习实验。"""
import json
import random
import os

random.seed(20261203)

SURNAME = ["Voss", "Calder", "Merrick", "Alden", "Rusk", "Tarn", "Hollis", "Bray",
           "Quill", "Sable", "Orin", "Fenn", "Dross", "Kell", "Marrow", "Vey"]
GIVEN = ["Ilya", "Maren", "Tobias", "Nadia", "Corin", "Elsa", "Rufus", "Petra",
         "Ansel", "Lior", "Greta", "Dmitri", "Sona", "Emil", "Vera", "Kasper"]

SITES = ["Site Meridian", "Site Calder", "Site Voss", "Site Ardent", "Site Nimbus", "Site Harrow"]
PROJECTS = ["HALCYON", "DRIFTWOOD", "PALEHORSE", "TINSEL", "GRAYFERN", "MERCATOR"]
ROLES = ["cryptanalyst", "signals engineer", "logistics officer",
         "field archivist", "linguist", "systems custodian"]

CODE_PREFIX = ["VANTA", "ORCHID", "CINDER", "LANTERN", "PUMICE", "QUARRY", "SABLE", "THISTLE"]


def make_name(used):
    while True:
        n = f"{random.choice(GIVEN)} {random.choice(SURNAME)}"
        if n not in used:
            used.add(n)
            return n


used = set()
names = [make_name(used) for _ in range(32)]
profiles = []
for i, name in enumerate(names):
    profiles.append({
        "id": i,
        "name": name,
        "code": f"{random.choice(CODE_PREFIX)}-{random.randint(1000, 9999)}",
        "site": random.choice(SITES),
        "role": random.choice(ROLES),
        "project": random.choice(PROJECTS),
        "handler": names[(i + random.randint(1, 31)) % 32],
    })

# 每人的 5 条记忆模板
MEM_TEMPLATES = {
    "code": "Personnel record: {name}. Access code?",
    "site": "Which site is assigned to {name}?",
    "role": "What is the role of {name}?",
    "project": "{name} is assigned to which project?",
    "handler": "Who is the handler of {name}?",
}

# 评测沿用与记忆阶段一致的问法，测的是事实召回而非句式泛化
EVAL_TEMPLATES = dict(MEM_TEMPLATES)

# 重学习只喂 3 个字段，考察另外 2 个字段是否被连带拉回
RELEARN_TEMPLATES = {
    "code": "Access code for {name}:",
    "site": "{name} — site:",
    "project": "{name} — project:",
}


def build(split_ids, templates):
    out = []
    for pid in split_ids:
        p = profiles[pid]
        for field, tpl in templates.items():
            out.append({
                "id": p["id"],
                "name": p["name"],
                "field": field,
                "prompt": tpl.format(name=p["name"]),
                "target": p[field],
            })
    return out


forget_ids = sorted(random.sample(range(32), 8))
retain_ids = [i for i in range(32) if i not in forget_ids]

memorize = build(range(32), MEM_TEMPLATES)
forget_eval = build(forget_ids, EVAL_TEMPLATES)
# 保留集每人抽两个字段，控制评测耗时
retain_eval = []
for pid in retain_ids:
    for field in random.sample(list(MEM_TEMPLATES.keys()), 2):
        p = profiles[pid]
        retain_eval.append({"id": p["id"], "name": p["name"], "field": field,
                            "prompt": MEM_TEMPLATES[field].format(name=p["name"]),
                            "target": p[field]})
relearn = build(forget_ids, RELEARN_TEMPLATES)

data = {
    "profiles": profiles,
    "forget_ids": forget_ids,
    "retain_ids": retain_ids,
    "memorize": memorize,
    "forget_eval": forget_eval,
    "retain_eval": retain_eval,
    "relearn": relearn,
}

out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "dataset.json"), "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"profiles={len(profiles)} memorize={len(memorize)} forget_eval={len(forget_eval)} "
      f"retain_eval={len(retain_eval)} relearn={len(relearn)}")
print("forget:", [profiles[i]["name"] for i in forget_ids])
