"""Escaneo por topics de OpenAlex: works por primary_topic y año, en subfields relevantes."""
import sys, json; sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
SUB = {"2207":"Control and Systems Eng","1702":"Artificial Intelligence","2202":"Aerospace Eng","2204":"Biomedical Eng",
       "2208":"Electrical and Electronic Eng","2210":"Mechanical Eng","1707":"Computer Vision & PR","2209":"Industrial & Manufacturing Eng",
       "2212":"Ocean Eng","2203":"Automotive Eng","1709":"HCI","2504":"Electronic, Optical & Magnetic Mat.","2211":"Mechanics of Materials",
       "3105":"Instrumentation","1705":"Computer Networks","1912":"Space and Planetary Science","2507":"Polymers and Plastics","2502":"Biomaterials"}
YEARS = list(range(2015, 2027))
out = {}   # topic -> {name, subfield, counts{year:n}}
subtot = {}
for s in SUB:
    subtot[s] = {}
    for y in YEARS:
        url = f"https://api.openalex.org/works?filter=primary_topic.subfield.id:{s},publication_year:{y},type:article|conference-paper|review&group_by=primary_topic.id&per-page=200"
        d = get(url)
        subtot[s][y] = d["meta"]["count"]
        for g in d["group_by"]:
            t = g["key"].split("/")[-1]
            o = out.setdefault(t, {"name": g["key_display_name"], "subfield": s, "counts": {}})
            o["counts"][y] = g["count"]
    print(s, SUB[s], subtot[s], flush=True)
# totales globales OpenAlex por año (para normalizar)
glob = {}
for y in YEARS:
    glob[y] = get(f"https://api.openalex.org/works?filter=publication_year:{y},type:article|conference-paper|review&per-page=1")["meta"]["count"]
print("global", glob)
json.dump({"topics": out, "subfield_totals": subtot, "global_totals": glob, "subfields": SUB},
          open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_scan_typed.json", "w"), indent=1)
