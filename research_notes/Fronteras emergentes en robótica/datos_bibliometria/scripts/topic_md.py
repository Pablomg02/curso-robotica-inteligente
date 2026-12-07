import json
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_series.json"))
G = {int(k): v for k, v in D["global"].items()}
rows = []
for t, o in D["topics"].items():
    y = {int(k): v for k, v in o["years"].items()}; g = lambda a: y.get(a, 0)
    rows.append(((g(2025)/g(2022))**(1/3)-1, t, o, y))
rows.sort(key=lambda r: -r[0])
out = ["| Topic OpenAlex (ID) | Subfield | 2016 | 2019 | 2022 | 2025 | 2026p | ×16→25 | Cuota 2025 / cuota 2016 | CAGR 22–25 | Consulta |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for c, t, o, y in rows:
    g = lambda a: y.get(a, 0)
    rel = (g(2025)/G[2025])/(g(2016)/G[2016])
    out.append(f"| {o['name']} ({t}) | {o['subfield']} | {g(2016)} | {g(2019)} | {g(2022)} | {g(2025)} | {g(2026)} | {g(2025)/g(2016):.1f} | {rel:.1f} | {100*c:.0f} % | [OA]({o['url'].replace('|','%7C')}) |")
out.append(f"| *Total OpenAlex (article, conference-paper, review)* | — | {G[2016]} | {G[2019]} | {G[2022]} | {G[2025]} | {G[2026]} | {G[2025]/G[2016]:.2f} | 1.0 | {100*((G[2025]/G[2022])**(1/3)-1):.0f} % | [OA](https://api.openalex.org/works?filter=type:article%7Cconference-paper%7Creview,publication_year:2010-2026&group_by=publication_year&per-page=200) |")
open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_table.md", "w").write("\n".join(out))
print("\n".join(l.split("| [OA]")[0] for l in out))
