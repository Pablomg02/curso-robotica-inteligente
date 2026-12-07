import sys; sys.path.insert(0, "/tmp/claude-0/s/078562749754/scratchpad/bibliometria/scripts")
from fetch import get
for y in (2019, 2022, 2024, 2025, 2026):
    d = get(f"https://api.openalex.org/works?filter=publication_year:{y}&group_by=type&per-page=50")
    print(y, [(g["key_display_name"], g["count"]) for g in d["group_by"][:8]])
for y in (2019, 2022, 2024, 2025, 2026):
    d = get(f"https://api.openalex.org/works?filter=publication_year:{y},primary_topic.subfield.id:1702&group_by=type&per-page=50")
    print("AI", y, [(g["key_display_name"], g["count"]) for g in d["group_by"][:8]])
    d = get(f"https://api.openalex.org/works?filter=publication_year:{y},primary_topic.subfield.id:1702&group_by=primary_location.source.id&per-page=10")
    print("   src", [(g["key_display_name"][:40], g["count"]) for g in d["group_by"][:6]])
