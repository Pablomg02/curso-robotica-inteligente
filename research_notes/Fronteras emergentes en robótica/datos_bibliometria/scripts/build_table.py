"""Tabla maestra: OpenAlex (article|conference-paper|review) + arXiv (todas las categorías y cs.RO), con clasificación."""
import json, os
B = "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/"
oa = json.load(open(B + "oa_terms.json")); oa2 = json.load(open(B + "oa_terms2.json"))
G = {int(k): v for k, v in oa.pop("__GLOBAL__").items()}; oa2.pop("__GLOBAL__")
oa.update(oa2)
ax = {}
for f in ("arxiv_terms.json",):
    if os.path.exists(B + f): ax.update(json.load(open(B + f)))
cal = json.load(open(B + "calib.json"))
ROB = {int(k): v for k, v in cal["robot_all"].items()}
def axn(t, s, y):
    v = ax.get(f"{t}|{s}|{y}"); return None if v is None else v["n"]
csro = {y: axn("__csRO__", "csro", y) for y in (2015, 2019, 2022, 2025, 2026)}
g_glob = (G[2025] / G[2022]) ** (1/3) - 1
g_rob = (ROB[2025] / ROB[2022]) ** (1/3) - 1
g_csro = (csro[2025] / csro[2022]) ** (1/3) - 1
rows = []
for t, o in oa.items():
    y = {int(k): v for k, v in o["years"].items()}
    g = lambda a: y.get(a, 0)
    c2225 = (g(2025) / g(2022)) ** (1/3) - 1 if g(2022) >= 5 else None
    c1925 = (g(2025) / g(2019)) ** (1/6) - 1 if g(2019) >= 5 else None
    r26 = g(2026) / g(2025) if g(2025) else None
    a = {yy: axn(t, "all", yy) for yy in (2015, 2019, 2022, 2025, 2026)}
    ac = {yy: axn(t, "csro", yy) for yy in (2022, 2025)}
    # clasificación (reglas explícitas)
    S = g(2025)
    if g(2022) < 5 and S >= 30:
        cls = "N (nuevo, despegue desde ~0)"
    elif c2225 is None:
        cls = "L (latente: muy pequeño)"
    elif S < 600 and c2225 > g_csro and (r26 is None or r26 >= 0.9):
        cls = "A (pequeño y acelerando)"
    elif S >= 600 and c2225 >= g_rob:
        cls = "B (grande y creciendo)"
    elif c2225 < g_rob:
        cls = "C (aplanándose / pierde cuota)" if S >= 60 else "L (latente: pequeño y plano)"
    else:
        cls = "M (crecimiento medio)"
    rows.append(dict(t=t, label=o["label"], y=y, c2225=c2225, c1925=c1925, r26=r26, a=a, ac=ac, cls=cls, query=o["query"]))
json.dump({"rows": rows, "bench": {"global_cagr2225": g_glob, "robot_cagr2225": g_rob, "csro_cagr2225": g_csro, "csro": csro, "global": G, "robot": ROB}},
          open(B + "master_table.json", "w"), indent=0)
print(f"Referencias CAGR 2022-25: OpenAlex global {100*g_glob:.1f}%  corpus robot {100*g_rob:.1f}%  arXiv cs.RO {100*g_csro:.1f}%")
fmt = lambda v: "–" if v is None else str(v)
pc = lambda v: "–" if v is None else f"{100*v:.0f}%"
for cls in sorted(set(r["cls"] for r in rows)):
    print("\n###", cls)
    print("| Tema | OA 2015 | OA 2019 | OA 2022 | OA 2025 | OA 2026p | CAGR 19–25 | CAGR 22–25 | 26p/25 | arXiv 2015 | arXiv 2019 | arXiv 2022 | arXiv 2025 | arXiv 2026p | cs.RO 2022 | cs.RO 2025 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted([r for r in rows if r["cls"] == cls], key=lambda r: -(r["c2225"] or 99)):
        y = r["y"]
        print(f"| {r['label']} | {y.get(2015,0)} | {y.get(2019,0)} | {y.get(2022,0)} | {y.get(2025,0)} | {y.get(2026,0)} | {pc(r['c1925'])} | {pc(r['c2225'])} | {'–' if r['r26'] is None else f'{r[chr(114)+chr(50)+chr(54)]:.2f}'} | "
              + " | ".join(fmt(r["a"][k]) for k in (2015, 2019, 2022, 2025, 2026)) + " | " + " | ".join(fmt(r["ac"][k]) for k in (2022, 2025)) + " |")
