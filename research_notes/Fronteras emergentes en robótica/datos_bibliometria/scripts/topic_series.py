"""Series por año de topics de OpenAlex relevantes para robótica (primary_topic, article|conference-paper|review)."""
import sys, json
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
TOP = ["T10462","T10653","T10586","T10868","T11486","T12784","T10879","T11170","T11615","T10571","T10191","T10709","T11687","T11023","T13715","T11133","T12611","T10338","T11082","T11701","T12449","T10406","T11192","T13382","T10616","T11737","T10249","T11099","T12128","T14423"]
TYPES = "type:article|conference-paper|review"
out = {}
for t in TOP:
    url = f"https://api.openalex.org/works?filter=primary_topic.id:{t},{TYPES},publication_year:2010-2026&group_by=publication_year&per-page=200"
    d = get(url)
    meta = get(f"https://api.openalex.org/topics/{t}")
    out[t] = {"name": meta["display_name"], "subfield": meta["subfield"]["display_name"], "keywords": meta.get("keywords", [])[:8],
              "url": url, "years": {int(g["key"]): g["count"] for g in d["group_by"]}}
G = {int(g["key"]): g["count"] for g in get(f"https://api.openalex.org/works?filter={TYPES},publication_year:2010-2026&group_by=publication_year&per-page=200")["group_by"]}
json.dump({"topics": out, "global": G}, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_series.json", "w"), indent=0)
rows = []
for t, o in out.items():
    y = o["years"]; g = lambda a: y.get(a, 0)
    c = (g(2025)/g(2022))**(1/3)-1
    rel = (g(2025)/G[2025])/(g(2016)/G[2016])
    rows.append((c, t, o, rel))
rows.sort(key=lambda r: -r[0])
for c, t, o, rel in rows:
    y = o["years"]; g = lambda a: y.get(a, 0)
    print(f"{t:7} {o['name'][:50]:50} {o['subfield'][:22]:22} " + " ".join(f"{g(a):>6}" for a in (2016,2019,2022,2025,2026)) + f"  x16-25={g(2025)/g(2016):4.1f} cuota25/cuota16={rel:4.1f} CAGR22-25={100*c:4.0f}%")
