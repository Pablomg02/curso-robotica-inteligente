import sys; sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
d = get("https://api.openalex.org/subfields?per-page=200")
print(d["meta"]["count"])
for s in d["results"]:
    f = s["field"]["display_name"]
    if f in ("Engineering", "Computer Science", "Physics and Astronomy", "Materials Science", "Neuroscience", "Earth and Planetary Sciences"):
        print(s["id"].split("/")[-1], f, "|", s["display_name"], "| topics:", len(s.get("topics", [])))
