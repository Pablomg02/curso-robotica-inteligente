import sys; sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
import urllib.parse as up
q = up.quote("robot OR robots OR robotic OR robotics")
for y in (2019, 2025):
    d = get(f"https://api.openalex.org/works?filter=title_and_abstract.search:{q},publication_year:{y},type:article|conference-paper|review&group_by=keywords.id&per-page=200")
    print(y, d["meta"]["count"], d["meta"].get("groups_count"), [(g["key_display_name"], g["count"]) for g in d["group_by"][:40]])
