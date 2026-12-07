import json
CT = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/corpus_topics.json"))
for c, minn in (("robot", 150), ("aerial", 120), ("spacerob", 25)):
    W = {y: CT[c][y]["works"] for y in CT[c]}
    print(f"\n== corpus {c}: works/año", W)
    rows = []
    for t, (n, k25) in CT[c]["2025"]["topics"].items():
        if k25 < minn: continue
        v = {y: CT[c][y]["topics"].get(t, (n, 0))[1] for y in ("2016", "2019", "2022", "2025", "2026")}
        share25 = k25 / W["2025"]; share16 = max(v["2016"], 1) / W["2016"]
        rows.append((k25 / max(v["2019"], 1), t, n, v, share25 / share16))
    rows.sort(key=lambda r: -r[0])
    for g, t, n, v, rel in rows[:30]:
        print(f"  {t:7} {n[:55]:55} " + " ".join(f"{v[y]:>5}" for y in v) + f"  x19-25={g:5.1f}  cuota25/cuota16={rel:5.1f}")
