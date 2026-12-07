"""Descubrimiento bottom-up de keywords: top-200 keywords por (corpus x topic) en 2025 y 2026."""
import sys, json, urllib.parse as up
sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
from corpus_defs import CORPORA, TYPES
CT = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/corpus_topics.json"))
MINT = {"robot": 120, "aerial": 120, "spacerob": 20}
disc = {}   # kwid -> {name, hits: {corpus|topic|year: count}}
for c, qq in CORPORA.items():
    q = up.quote(qq)
    topics = [t for t, (n, k) in CT[c]["2025"]["topics"].items() if k >= MINT[c]]
    slices = [None] + topics
    print(c, len(slices), "slices", flush=True)
    for y in (2025, 2026):
        for t in slices:
            f = f"title_and_abstract.search:{q},publication_year:{y},{TYPES},primary_topic.domain.id:!4" + (f",primary_topic.id:{t}" if t else "")
            d = get(f"https://api.openalex.org/works?filter={f}&group_by=keywords.id&per-page=200", sleep=0.1)
            for g in d["group_by"]:
                k = g["key"].split("/")[-1]
                o = disc.setdefault(k, {"name": g["key_display_name"], "hits": {}})
                o["hits"][f"{c}|{t}|{y}"] = g["count"]
json.dump(disc, open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_discovery.json", "w"))
print("keywords discovered", len(disc))
