import json, re
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_timeseries.json"))
C = D.pop("__CORPUS__")
pat = re.compile(r"robot|uav|drone|aerial|quadrotor|multirotor|manipul|locomot|grasp|legged|humanoid|quadruped|biped|soft |actuat|tactile|haptic|swarm|embodied|policy|policies|sim-to-real|teleoper|exoskel|prosthe|gripper|gait|odometry|slam|navigation|flight|perch|flapping|insect|micro|nano|morph|underwater|marine|space|orbit|lunar|mars|planet|rover|satellite|skin|muscle|origami|tensegrity|continuum|vision-language|action|dexter|in-hand|loco|world model|imitation|demonstration|reward|planning|control|autonom|vehicle|aircraft|evtol|air mobility|low-altitude|counter|fpv|warfare|splatting|radiance|neuromorphic|event|spiking|reservoir|liquid|hydrogel|magnetic|bioinspired|bio-inspired|biohybrid|evolution|co-design|self-|reconfigur|modular|construction|printing|agricultur|harvest|weeding|forest|ocean|fish|bird|bat|wing|hover", re.I)
excl = re.compile(r"process automation|YOLO|business|education|teaching|students|STEM|robo-advis|chatbot|customer|consumer|tourism|hospitality|employee|accounting|auditing|financial|fraud|marketing|policy (making|makers)|public policy|climate policy|agricultural policy|energy policy|monetary", re.I)
rows = []
for k, o in D.items():
    if not pat.search(o["name"]) or excl.search(o["name"]): continue
    y = {int(a): b for a, b in o["years"].items()}
    g = lambda t: y.get(t, 0)
    if g(2025) < 25: continue
    rows.append((o["name"], g(2015), g(2019), g(2022), g(2025), g(2026), g(2025)/max(g(2022),1), g(2025)/max(g(2019),1), min([t for t in range(2010,2027) if g(t)>=5] or [2027])))
small = [r for r in rows if r[4] <= 800 and r[6] >= 2.2]
small.sort(key=lambda r: -r[6])
print(f"{'keyword (corpus robot∪aerial, sin salud)':52} 2015  2019  2022  2025 2026p  x22-25  x19-25 1er>=5")
for r in small:
    print(f"{r[0][:52]:52} {r[1]:4} {r[2]:5} {r[3]:5} {r[4]:5} {r[5]:5}  {r[6]:6.1f}  {r[7]:6.1f}  {r[8]}")
print(len(small))
