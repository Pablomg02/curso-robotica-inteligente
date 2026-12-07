import json, sys, math
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_timeseries.json"))
C = {int(k): v for k, v in D.pop("__CORPUS__").items()}
print("corpus unión por año:", {y: C[y] for y in sorted(C)})
gC = C[2025] / C[2022]
rows = []
for k, o in D.items():
    y = {int(a): b for a, b in o["years"].items()}
    g = lambda t: y.get(t, 0)
    n25 = g(2025)
    if n25 < int(sys.argv[2]) if len(sys.argv) > 2 else 30: continue
    peak_year = max(range(2010, 2026), key=lambda t: g(t))
    rows.append(dict(k=k, name=o["name"], y=y, n15=g(2015), n16=g(2016), n19=g(2019), n22=g(2022), n25=n25, n26=g(2026),
                     x1925=n25 / max(g(2019), 1), x2225=n25 / max(g(2022), 1), x26=g(2026) / max(n25, 1),
                     first=min([t for t in range(2010, 2027) if g(t) >= 5] or [2027]), peak=peak_year))
mode = sys.argv[1]
if mode == "small":   # pequeño y acelerando
    sel = [r for r in rows if r["n25"] <= 600 and r["x2225"] >= 2.0 and r["n22"] <= 150]
    sel.sort(key=lambda r: -(r["x2225"]))
elif mode == "big":
    sel = [r for r in rows if r["n25"] >= 600]
    sel.sort(key=lambda r: -r["x2225"])
elif mode == "flat":
    sel = [r for r in rows if r["n19"] >= 60 and r["x1925"] < 1.0]
    sel.sort(key=lambda r: r["x1925"])
elif mode == "mid":
    sel = [r for r in rows if 150 < r["n22"] and r["n25"] < 1500]
    sel.sort(key=lambda r: -r["x2225"])
print(f"crec. corpus 2022->2025: x{gC:.2f};  n={len(sel)}")
print(f"{'keyword':48} {'2015':>5} {'2016':>5} {'2019':>5} {'2022':>5} {'2025':>5} {'2026p':>5}  x19-25  x22-25  26/25  1er año>=5")
for r in sel[:int(sys.argv[3]) if len(sys.argv) > 3 else 120]:
    print(f"{r['name'][:48]:48} {r['n15']:5} {r['n16']:5} {r['n19']:5} {r['n22']:5} {r['n25']:5} {r['n26']:5}  {r['x1925']:6.1f}  {r['x2225']:6.1f}  {r['x26']:5.2f}  {r['first']}")
