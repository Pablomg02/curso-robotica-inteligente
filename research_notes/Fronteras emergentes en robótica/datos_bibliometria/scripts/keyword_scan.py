"""Escaneo bottom-up de keywords de OpenAlex (vocabulario abierto) en un corpus definido por búsqueda,
paginando group_by=keywords.id con cursor. Uso: keyword_scan.py <corpus> <year>"""
import sys, json, os, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
CORPORA = {
  "robot": "robot OR robots OR robotic OR robotics",
  "aerial": 'UAV OR UAVs OR drone OR drones OR quadrotor OR quadcopter OR multirotor OR "unmanned aerial"',
}
corpus, year = sys.argv[1], int(sys.argv[2])
q = up.quote(CORPORA[corpus])
base = (f"https://api.openalex.org/works?filter=title_and_abstract.search:{q},publication_year:{year},"
        f"type:article|conference-paper|review,primary_topic.domain.id:!4&group_by=keywords.id&per-page=200")
cur = "*"; counts = {}; pages = 0; total = None
while cur:
    d = get(base + "&cursor=" + up.quote(cur), sleep=0.1)
    total = d["meta"]["count"]
    for g in d["group_by"]:
        counts[g["key_display_name"]] = counts.get(g["key_display_name"], 0) + g["count"]
    cur = d["meta"].get("next_cursor"); pages += 1
    if not d["group_by"]: break
out = f"/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_{corpus}_{year}.json"
json.dump({"query": base, "works": total, "pages": pages, "counts": counts}, open(out, "w"))
print(corpus, year, "works", total, "pages", pages, "keywords", len(counts), flush=True)
