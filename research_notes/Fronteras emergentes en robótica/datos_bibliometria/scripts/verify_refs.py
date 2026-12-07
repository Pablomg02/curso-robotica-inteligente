import sys; sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
for doi in ["10.48550/arxiv.2307.15818", "10.48550/arxiv.2303.04137", "10.1145/3592433", "10.1073/pnas.1910837117", "10.1126/scirobotics.aar7650", "10.1016/j.respol.2015.06.006", "10.48550/arxiv.2410.24164", "10.15607/rss.2023.xix.026"]:
    try:
        w = get(f"https://api.openalex.org/works/doi:{doi}")
        a = [x["author"]["display_name"] for x in w.get("authorships", [])][:3]
        src = (w.get("primary_location") or {}).get("source") or {}
        print(doi, "|", w["title"], "|", a, "|", w["publication_year"], "|", src.get("display_name"), "| cited_by", w.get("cited_by_count"))
    except Exception as e:
        print(doi, "ERR", e)
