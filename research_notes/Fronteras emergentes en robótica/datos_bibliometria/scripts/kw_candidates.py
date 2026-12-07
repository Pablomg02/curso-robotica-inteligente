import json, collections
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_discovery.json"))
est = {}
for k, o in D.items():
    best = 0
    for c in ("robot", "aerial", "spacerob"):
        for y in ("2025", "2026"):
            whole = o["hits"].get(f"{c}|None|{y}", 0)
            sl = sum(v for kk, v in o["hits"].items() if kk.startswith(c + "|") and kk.endswith("|" + y) and "|None|" not in kk)
            best = max(best, whole, sl)
    est[k] = best
for th in (10, 15, 20, 25, 30, 40, 50):
    print(th, sum(1 for v in est.values() if v >= th))
cands = sorted([k for k, v in est.items() if v >= 20], key=lambda k: -est[k])
json.dump({k: [D[k]["name"], est[k]] for k in cands}, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_candidates.json", "w"))
print([D[k]["name"] for k in cands[:50]])
