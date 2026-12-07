# Términos añadidos a partir del escaneo bottom-up de keywords (y correcciones de ambigüedad)
from terms import ph, ax, R, RA, aR, aRA
T2 = [
 ("diffusion_policy_R","Diffusion policy (+robot)", f'({ph("diffusion policy","diffusion policies")}) AND {R}', f'{ax("diffusion policy","diffusion policies")} AND {aR}'),
 ("cbf","Control barrier functions", ph("control barrier function","control barrier functions"), ax("control barrier function","control barrier functions")),
 ("contact_rich","Contact-rich manipulation", ph("contact-rich manipulation","contact-rich"), ax("contact-rich manipulation","contact-rich")),
 ("wbc_humanoid","Whole-body control / humanoid locomotion", ph("whole-body control","humanoid locomotion","whole-body controller"), ax("whole-body control","humanoid locomotion","whole-body controller")),
 ("low_alt_econ","Low-altitude economy", ph("low-altitude economy","low altitude economy"), ax("low-altitude economy","low altitude economy")),
 ("counter_uas","Counter-UAS / FPV / drone warfare", ph("counter-UAS","counter-drone","anti-drone","FPV drone","FPV drones","first-person view drone","first-person view drones","drone warfare"), ax("counter-UAS","counter-drone","anti-drone","FPV drone","FPV drones","drone warfare")),
 ("lunar_south","Lunar south pole", ph("lunar south pole","south pole of the Moon"), ax("lunar south pole","south pole of the Moon")),
 ("mag_soft","Magnetic soft robots / magneto-active", ph("magnetic soft robot","magnetic soft robots","magnetically actuated soft robot","magneto-active","magnetoactive","hard-magnetic soft"), ax("magnetic soft robot","magnetic soft robots","magneto-active","magnetoactive","hard-magnetic soft")),
 ("self_powered","Self-powered sensing + robots", f'({ph("self-powered sensor","self-powered sensors","self-powered sensing","triboelectric")}) AND {RA}', f'{ax("self-powered sensor","self-powered sensing","triboelectric")} AND {aRA}'),
 ("flow_matching_R","Flow matching + robots", f'"flow matching" AND {R}', f'all:"flow matching" AND {aR}'),
 ("gnss_denied","GNSS/GPS-denied navigation", ph("GNSS-denied","GPS-denied"), ax("GNSS-denied","GPS-denied")),
 ("lio","LiDAR-inertial odometry", ph("LiDAR-inertial odometry","lidar inertial odometry","LiDAR-inertial"), ax("LiDAR-inertial odometry","LiDAR-inertial")),
 ("vln","Vision-and-language navigation", ph("vision-and-language navigation","vision-language navigation"), ax("vision-and-language navigation","vision-language navigation")),
 ("world_action","Robot learning from human video / egocentric data", f'({ph("human video","human videos","egocentric video","egocentric videos")}) AND {R}', f'{ax("human video","human videos","egocentric video","egocentric videos")} AND {aR}'),
 ("tactile_vb","Vision-based tactile sensor (GelSight-type)", ph("vision-based tactile","visuotactile","visuo-tactile","GelSight","optical tactile sensor"), ax("vision-based tactile","visuotactile","visuo-tactile","GelSight","optical tactile sensor")),
 ("bioinsp_flight","Bio-inspired aerial robots (bird/bat/insect)", f'({ph("bird-inspired","bat-inspired","insect-inspired","bioinspired flight","bio-inspired flight")}) AND {RA}', f'{ax("bird-inspired","bat-inspired","insect-inspired","bio-inspired flight")} AND {aRA}'),
 ("space_rob_ai","Space robotics + learning", f'({ph("space robot","space robots","space robotics","on-orbit")}) AND ({ph("reinforcement learning","deep learning","machine learning","neural network")})', f'{ax("space robot","space robots","space robotics","on-orbit")} AND {ax("reinforcement learning","deep learning","machine learning","neural network")}'),
 ("robot_safety_verif","Formal verification / runtime assurance of autonomy", f'({ph("formal verification","runtime assurance","runtime monitoring","safety verification")}) AND {RA}', f'{ax("formal verification","runtime assurance","runtime monitoring","safety verification")} AND {aRA}'),
 ("onboard_edge","Onboard/edge AI on drones/robots", f'({ph("edge AI","onboard inference","on-board inference","TinyML","tiny machine learning","Jetson")}) AND {RA}', f'{ax("edge AI","onboard inference","TinyML","Jetson")} AND {aRA}'),
 ("nano_drone","Nano-drones / pocket-size UAVs", ph("nano-drone","nano-drones","nano drone","nano drones","nano-UAV","nano-UAVs","Crazyflie","nano quadrotor","nano-quadrotor"), ax("nano-drone","nano-drones","nano drone","nano-UAV","Crazyflie","nano-quadrotor")),
]
