"""Trayectorias OpenAlex por término: works/año (article|conference-paper|review), title_and_abstract.search."""
import sys, json, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
from terms2 import T2 as T
TYPES = "type:article|conference-paper|review"
out = {}
for tid, label, oaq, _ in T:
    url = f"https://api.openalex.org/works?filter=title_and_abstract.search:{up.quote(oaq)},{TYPES},publication_year:2000-2026&group_by=publication_year&per-page=200"
    d = get(url, sleep=0.3)
    out[tid] = {"label": label, "query": oaq, "url": url, "years": {int(g["key"]): g["count"] for g in d["group_by"]}}
    y = out[tid]["years"]
    print(f"{tid:18} 2015={y.get(2015,0):6} 2019={y.get(2019,0):6} 2022={y.get(2022,0):6} 2025={y.get(2025,0):6} 2026p={y.get(2026,0):6}", flush=True)
# baseline
d = get(f"https://api.openalex.org/works?filter={TYPES},publication_year:2000-2026&group_by=publication_year&per-page=200")
out["__GLOBAL__"] = {int(g["key"]): g["count"] for g in d["group_by"]}
json.dump(out, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/oa_terms2.json", "w"), indent=0)
