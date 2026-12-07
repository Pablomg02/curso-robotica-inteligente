from terms import ph, ax, R, RA, aR, aRA
T3 = [
 ("collective_constr_R","Swarm / collective construction (+robot)", f'({ph("collective construction","swarm construction","termite-inspired","collective robotic construction")}) AND {R}', f'{ax("collective construction","swarm construction","termite-inspired")} AND {aR}'),
 ("open_ended_R","Open-endedness (+robot/agent/RL)", f'({ph("open-ended learning","open-endedness","open-ended evolution")}) AND (robot OR robots OR robotic OR agent OR agents OR "reinforcement learning")', ""),
 ("alife_R","Artificial life (+robot)", f'"artificial life" AND {R}', ""),
 ("quantum_R_strict","Quantum computing/sensing + robotics (estricto)", f'({ph("quantum computing","quantum computer","quantum sensing","quantum sensor","quantum sensors","quantum machine learning","quantum reinforcement learning")}) AND {R}', ""),
]
