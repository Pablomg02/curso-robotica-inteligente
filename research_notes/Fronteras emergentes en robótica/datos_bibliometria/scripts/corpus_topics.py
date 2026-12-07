import sys, json, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
CORPORA = {
  "robot": "robot OR robots OR robotic OR robotics",
  "aerial": 'UAV OR UAVs OR drone OR drones OR quadrotor OR quadcopter OR multirotor OR "unmanned aerial"',
  "spacerob": '(robot OR robots OR robotic OR robotics OR rover OR rovers OR rotorcraft OR "autonomous") AND (spacecraft OR "on-orbit" OR "in-space" OR orbital OR lunar OR moon OR mars OR martian OR planetary OR asteroid OR venus OR titan)',
}
res = {}
for c, qq in CORPORA.items():
    q = up.quote(qq)
    res[c] = {}
    for y in (2016, 2019, 2022, 2025, 2026):
        d = get(f"https://api.openalex.org/works?filter=title_and_abstract.search:{q},publication_year:{y},type:article|conference-paper|review,primary_topic.domain.id:!4&group_by=primary_topic.id&per-page=200")
        res[c][y] = {"works": d["meta"]["count"], "topics": {g["key"].split('/')[-1]: (g["key_display_name"], g["count"]) for g in d["group_by"]}}
        print(c, y, d["meta"]["count"], d["meta"]["groups_count"], flush=True)
json.dump(res, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/corpus_topics.json", "w"), indent=0)
for c in res:
    t25 = res[c][2025]["topics"]
    print("\n==", c, "top topics 2025 (count 2016/2019/2022/2025)")
    for t, (n, k) in sorted(t25.items(), key=lambda x: -x[1][1])[:45]:
        prev = [res[c][y]["topics"].get(t, ("", 0))[1] for y in (2016, 2019, 2022)]
        print(f"  {t:7} {n[:60]:60} {prev} {k}")
