"""Genera las tablas markdown finales (con enlaces a las consultas) a partir de los JSON."""
import json, os
B = "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/"
oa = json.load(open(B + "oa_terms.json")); oa2 = json.load(open(B + "oa_terms2.json"))
G = {int(k): v for k, v in oa.pop("__GLOBAL__").items()}; oa2.pop("__GLOBAL__"); oa.update(oa2)
oa3 = json.load(open(B + "oa_terms3.json")); oa3.pop("__GLOBAL__"); oa.update(oa3)
EXCL = {"diffusion_policy", "collective_constr", "quantum_rob", "open_ended"}
for e in EXCL: oa.pop(e)
ax = json.load(open(B + "arxiv_terms.json"))
cal = json.load(open(B + "calib.json")); ROB = {int(k): v for k, v in cal["robot_all"].items()}
def axn(t, s, y):
    v = ax.get(f"{t}|{s}|{y}"); return (None, None) if v is None else (v["n"], v["url"])
csro = {y: axn("__csRO__", "csro", y)[0] for y in (2015, 2019, 2022, 2025, 2026)}
g_rob = (ROB[2025] / ROB[2022]) ** (1/3) - 1
TH_A = 0.25
def cls_of(y):
    g = lambda a: y.get(a, 0)
    S = g(2025)
    c = (g(2025) / g(2022)) ** (1/3) - 1 if g(2022) >= 10 else None
    if c is None:
        return ("N" if S >= 30 else "L"), c
    if S >= 600:
        return ("B" if c >= g_rob else "C"), c
    if c >= TH_A: return "A", c
    if c >= g_rob: return "M", c
    return ("C" if S >= 60 else "L"), c
safe = lambda u: u.replace("|", "%7C")
rows = []
for t, o in oa.items():
    y = {int(k): v for k, v in o["years"].items()}
    cl, c = cls_of(y)
    c19 = (y.get(2025,0) / y[2019]) ** (1/6) - 1 if y.get(2019, 0) >= 10 else None
    rows.append((cl, c, c19, t, o, y))
order = {"N": 0, "A": 1, "M": 2, "B": 3, "C": 4, "L": 5}
names = {"N": "N — nuevos (base ≈0 en 2022, despegue 2023–2026)", "A": "A — pequeños y acelerando (2025 < 600 y CAGR 22–25 ≥ 25 %)",
         "M": "M — pequeños con crecimiento medio (17–25 %/año, al ritmo de la robótica)", "B": "B — grandes y creciendo (≥ 600 en 2025 y CAGR ≥ 17,2 %)",
         "C": "C — aplanándose o perdiendo cuota (CAGR 22–25 < 17,2 %)", "L": "L — nichos latentes (< 60/año y planos)"}
pc = lambda v: "–" if v is None else f"{100*v:.0f} %"
out = []
for k in sorted(names, key=lambda x: order[x]):
    rr = sorted([r for r in rows if r[0] == k], key=lambda r: -(r[1] if r[1] is not None else (r[5].get(2025,0) / 1000 + 10)))
    out.append(f"\n#### {names[k]}\n")
    out.append("| Tema | OA 2015 | OA 2019 | OA 2022 | OA 2025 | OA 2026p | ×19→25 | CAGR 22–25 | 26p/25 | arXiv 2015 | arXiv 2019 | arXiv 2022 | arXiv 2025 | arXiv 2026p | cs.RO 2025 | Consultas |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for cl, c, c19, t, o, y in rr:
        g = lambda a: y.get(a, 0)
        x19 = f"{g(2025)/g(2019):.1f}" if g(2019) >= 5 else "–"
        r26 = f"{g(2026)/g(2025):.2f}" if g(2025) else "–"
        a = [axn(t, "all", yy)[0] for yy in (2015, 2019, 2022, 2025, 2026)]
        a25url = axn(t, "all", 2025)[1]
        cr = axn(t, "csro", 2025)[0]
        f = lambda v: "n.d." if v is None else str(v)
        links = f"[OA]({safe(o['url'])})" + (f" · [arXiv 2025]({safe(a25url)})" if a25url else "")
        out.append(f"| {o['label']} | {g(2015)} | {g(2019)} | {g(2022)} | {g(2025)} | {g(2026)} | {x19} | {pc(c)} | {r26} | " + " | ".join(f(v) for v in a) + f" | {f(cr)} | {links} |")
open(B + "tables.md", "w").write("\n".join(out))
print(f"g_rob={g_rob:.4f} csro={csro} G2022={G[2022]} G2025={G[2025]} ROB2022={ROB[2022]} ROB2025={ROB[2025]}")
from collections import Counter; print(Counter(r[0] for r in rows))
