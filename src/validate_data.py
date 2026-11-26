import json, collections

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

splits = {s: load(f"data/interim/{s}.jsonl") for s in ["train", "calib", "dev"]}
LABELS = {"Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"}

for name, rows in splits.items():
    assert rows, name
    assert all(x["claim"].strip() for x in rows), f"{name}: claim vacío"
    assert all(x["label"] in LABELS for x in rows), f"{name}: etiqueta inválida"
    assert len({x["claim_id"] for x in rows}) == len(rows), f"{name}: claim_id duplicado"
    print(name, len(rows), dict(collections.Counter(x["label"] for x in rows)))

train_claims = {x["claim"].lower().strip() for x in splits["train"]}
dev_claims = {x["claim"].lower().strip() for x in splits["dev"]}
assert not (train_claims & dev_claims), "fuga train/dev"
assert not (train_claims & {x["claim"].lower().strip() for x in splits["calib"]}), "fuga train/calib"
print("OK")