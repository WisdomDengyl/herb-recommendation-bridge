"""Check generated submissions using the organizer's own data reader."""

import sys
from official import ROOT, OUT, verify

verify()
sys.path.insert(0, str(ROOT))
from data import load_data, read_csv, id_list, integer

features, labels, test, herbs, symptoms = load_data(ROOT / "data")
for filename in sys.argv[1:]:
    rows = read_csv(OUT / filename, ["user_id", "item_ids"])
    if [integer(r["user_id"]) for r in rows] != list(test):
        raise ValueError("Wrong ID list")
    seen = {}
    for r in rows:
        uid = integer(r["user_id"])
        key = tuple(sorted(test[uid]))
        top = id_list(r["item_ids"], len(herbs))
        if len(top) != 5 or seen.setdefault(key, top) != top:
            raise ValueError("Wrong length or inconsistent ranking for equivalent queries")
    print(filename, len(rows), "valid rows,", len(seen), "distinct symptom sets")
