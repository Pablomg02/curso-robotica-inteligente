import json, urllib.parse as up
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_timeseries.json"))
C = D.pop("__CORPUS__")
UNION = 'robot OR robots OR robotic OR robotics OR UAV OR UAVs OR drone OR drones OR quadrotor OR quadcopter OR multirotor OR "unmanned aerial" OR rover OR rovers OR rotorcraft'
q = up.quote(UNION)
idx = {o["name"]: k for k, o in D.items()}
groups = {
 "Emergentes desde ~0 (2023–2024) o pequeños que aceleran": ["vision-language-action models","diffusion policy","flow matching","embodied AI","embodied agents","3D Gaussian Splatting","long-horizon manipulation","contact-rich manipulation","humanoid locomotion","loco-manipulation","whole-body control","vision-and-language navigation","sim-to-real gap","LiDAR-inertial odometry","model predictive path integral","control barrier functions","safety-critical control","prescribed-time control","physics-informed neural networks","Jetson Orin Nano","edge AI","low-altitude economy","FPV drones","counter-UAS","electronic warfare","lunar south pole","magnetic soft robots","photothermal actuation","self-powered sensing","event cameras","neuromorphic computing","GNSS-denied navigation","space-air-ground integrated networks","integrated sensing and communication"],
 "Grandes (≥ 600 en 2025)": ["large language models","proximal policy optimization","digital twin","precision agriculture","UAV swarms","robotic manipulation","deep reinforcement learning","imitation learning","soft robotics","humanoid robots","quadrotor","mobile robots","human-robot interaction"],
 "Picos o caídas (hype que se agota o sustitución)": ["neural radiance fields","ChatGPT","YOLOv5","YOLOv7","YOLOv8","YOLOv11","Robot Operating System","Fourth Industrial Revolution","Industry 4.0","blockchain","convolutional neural networks","reconfigurable intelligent surface"],
}
yrs = (2015, 2019, 2022, 2023, 2024, 2025, 2026)
out = ["| Keyword OpenAlex | " + " | ".join(str(y) if y < 2026 else "2026p" for y in yrs) + " | ×22→25 | Consulta |", "|---|" + "---:|" * len(yrs) + "---:|---|"]
out.append("| *Corpus unión (base)* | " + " | ".join(str(C[str(y)]) for y in yrs) + f" | {C['2025']/C['2022']:.2f} | [OA](https://api.openalex.org/works?filter=title_and_abstract.search:{q},type:article%7Cconference-paper%7Creview,primary_topic.domain.id:!4,publication_year:2010-2026&group_by=publication_year) |")
for g, names in groups.items():
    out.append(f"| **{g}** |" + " |" * (len(yrs) + 2))
    for n in names:
        k = idx[n]; y = D[k]["years"]; v = lambda a: y.get(str(a), 0)
        x = f"{v(2025)/v(2022):.1f}" if v(2022) >= 5 else "–"
        url = f"https://api.openalex.org/works?filter=keywords.id:{k},title_and_abstract.search:{q},type:article%7Cconference-paper%7Creview,primary_topic.domain.id:!4,publication_year:2010-2026&group_by=publication_year"
        out.append(f"| {n} | " + " | ".join(str(v(a)) for a in yrs) + f" | {x} | [OA]({url}) |")
open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/kw_table.md", "w").write("\n".join(out))
print("\n".join(l.split("| [OA]")[0] for l in out))
