"""Conteos arXiv por término y año (submittedDate), todas las categorías y restringido a cat:cs.RO.
Lee opensearch:totalResults. Pausa >=3.5 s entre llamadas (política de arXiv)."""
import sys, json, re, time, urllib.parse as up, os
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
from terms import T
YEARS = {2015: ("201501010000", "201512312359"), 2019: ("201901010000", "201912312359"), 2022: ("202201010000", "202212312359"),
         2025: ("202501010000", "202512312359"), 2026: ("202601010000", "202612062359")}
OUT = "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/arxiv_terms.json"
out = json.load(open(OUT)) if os.path.exists(OUT) else {}
def count(q):
    url = "https://export.arxiv.org/api/query?search_query=" + up.quote(q, safe=":") + "&max_results=1"
    for k in range(6):
        try:
            x = get(url, sleep=3.6, raw=True, retries=1)
            m = re.search(r"<opensearch:totalResults>(\d+)</opensearch:totalResults>", x)
            if m: return int(m.group(1)), url
        except Exception:
            time.sleep(20 * (k + 1))
    return None, url
jobs = []
for y in YEARS: jobs.append(("__csRO__", "csro", y, "cat:cs.RO"))
for tid, label, _, axq in T: jobs += [(tid, "all", y, axq) for y in YEARS]
for tid, label, _, axq in T: jobs += [(tid, "csro", y, f"({axq}) AND cat:cs.RO") for y in YEARS]
for tid, scope, y, q in jobs:
    key = f"{tid}|{scope}|{y}"
    if key in out and out[key]["n"] is not None: continue
    a, b = YEARS[y]
    n, url = count(f"{q} AND submittedDate:[{a} TO {b}]")
    out[key] = {"n": n, "url": url}
    json.dump(out, open(OUT, "w"), indent=0)
    print(key, n, flush=True)
print("done")
