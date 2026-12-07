import sys, json, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
TYPES = "type:article|conference-paper|review"
Q = {"rl_all": '"reinforcement learning"', "dl_all": '"deep learning"', "rl_robot": '"reinforcement learning" AND (robot OR robots OR robotic OR robotics)',
     "soft_robot": '"soft robot" OR "soft robots" OR "soft robotic" OR "soft robotics"', "robot_all": "robot OR robots OR robotic OR robotics"}
out = {}
for k, q in Q.items():
    d = get(f"https://api.openalex.org/works?filter=title_and_abstract.search:{up.quote(q)},{TYPES},publication_year:1990-2026&group_by=publication_year&per-page=200")
    out[k] = {int(g["key"]): g["count"] for g in d["group_by"]}
d = get(f"https://api.openalex.org/works?filter={TYPES},publication_year:1990-2026&group_by=publication_year&per-page=200")
out["global"] = {int(g["key"]): g["count"] for g in d["group_by"]}
json.dump(out, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/calib.json", "w"))
print("año   " + "  ".join(f"{k:>10}" for k in out))
for y in range(1995, 2027):
    print(y, "  ".join(f"{out[k].get(y,0):>10}" for k in out))
