import json, re
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_scan_typed.json"))
G = {int(k): v for k, v in D["global_totals"].items()}
pat = re.compile(r"robot|uav|drone|aerial|space|satellite|spacecraft|orbit|planet|lunar|mars|swarm|micro|soft|actuat|exoskel|prosthe|tactile|haptic|grasp|locomot|legged|humanoid|autonom|navigation|slam|lidar|manipulat|aircraft|flight|propul|rocket|rehabilit|brain|neuromorph|vehicle|underwater|marine|agricult|sensor|skin|wearable|gesture|teleoper|surgical|metamaterial|origami|morph|insect|bio-inspired|biomimetic|self-assembl|reservoir|event|3d print|additive|human-robot|reinforcement|embodied|vision|point cloud|guidance|control", re.I)
rows = []
for t, o in D["topics"].items():
    if not pat.search(o["name"]): continue
    c = {int(k): v for k, v in o["counts"].items()}
    g = lambda y: c.get(y, 0)
    if g(2025) < 100: continue
    r = g(2025) / max(g(2016), 1); r19 = g(2025) / max(g(2019), 1)
    norm = (g(2025) / G[2025]) / (max(g(2016),1) / G[2016])
    c22 = (g(2025) / max(g(2022), 1)) ** (1/3) - 1
    rows.append((r19, t, o["name"], D["subfields"][o["subfield"]], [g(y) for y in (2015,2016,2019,2022,2025,2026)], r, norm, c22))
rows.sort(key=lambda x: -x[0])
for r19, t, n, s, cs, r, norm, c22 in rows:
    print(f"{t:7} {n[:58]:58} {s[:16]:16} " + " ".join(f"{v:>6}" for v in cs) + f"  x16={r:5.1f} x19={r19:4.1f} norm={norm:5.1f} cagr22-25={100*c22:4.0f}%")
print(len(rows))
