"""Serie temporal 2010-2026 de cada keyword candidata dentro del corpus unión (robot|aerial|rover)."""
import sys, json, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
from corpus_defs import TYPES
UNION = 'robot OR robots OR robotic OR robotics OR UAV OR UAVs OR drone OR drones OR quadrotor OR quadcopter OR multirotor OR "unmanned aerial" OR rover OR rovers OR rotorcraft'
q = up.quote(UNION)
C = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_candidates.json"))
out = {}
# baseline: corpus total per year
d = get(f"https://api.openalex.org/works?filter=title_and_abstract.search:{q},{TYPES},primary_topic.domain.id:!4,publication_year:2010-2026&group_by=publication_year&per-page=200")
out["__CORPUS__"] = {g["key"]: g["count"] for g in d["group_by"]}
for i, (k, (name, est)) in enumerate(C.items()):
    try:
        d = get(f"https://api.openalex.org/works?filter=keywords.id:{k},title_and_abstract.search:{q},{TYPES},primary_topic.domain.id:!4,publication_year:2010-2026&group_by=publication_year&per-page=200", sleep=0.05)
    except Exception as e:
        print("ERR", k, e, flush=True); continue
    out[k] = {"name": name, "years": {g["key"]: g["count"] for g in d["group_by"]}}
    if i % 200 == 0:
        print(i, name, out[k]["years"], flush=True)
        json.dump(out, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_timeseries.json", "w"))
json.dump(out, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_timeseries.json", "w"))
print("done", len(out))
