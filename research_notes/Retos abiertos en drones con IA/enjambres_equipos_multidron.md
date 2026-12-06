# Sistemas multidron, enjambres aéreos y equipos humano–dron: estado del arte y problemas abiertos (diciembre de 2026)

Notas de investigación para el informe de objetivos de tesis. Cómo leer las marcas:

- **[búsqueda]**: comprobado en esta sesión (6-12-2026) en el resumen, el abstract o la nota de prensa de la fuente primaria, a través del buscador. No se leyó el PDF completo: arxiv.org y api.crossref.org no eran accesibles desde esta sesión (habría que permitirlos en la red del entorno), y el cupo de búsquedas compartido (200 por turno) se agotó a mitad del trabajo.
- **[curso: tema]**: verificado antes en su fuente al escribir ese tema del curso (`temas/<tema>/index.html`, con DOI o arXiv en su lista de referencias). Se reutiliza tal cual.
- **(preprint)**: sin revisión por pares a fecha de la fuente.
- Todo lo que no se pudo comprobar está en «Gaps», marcado como «sin verificar», nunca en «Cited Findings».

## 1. Despliegues reales de enjambres fuera del laboratorio: tamaños, velocidades, entornos y qué es centralizado

### Takeaway
Los enjambres aéreos que vuelan de verdad fuera del laboratorio son pocos, pequeños y homogéneos: 30 drones al aire libre con bandada descentralizada pero en un recinto de paredes virtuales GPS (2018), 10 microdrones en un bosque de bambú sin GPS ni mapas (2022), 6 Crazyflie que exploran un edificio (2019), y en lo militar ~100–174 robots aire-tierra con un solo operador (DARPA OFFSET, 2021). Lo que funciona en real es planificación o reglas locales con vecinos cercanos y nada central en vuelo; la coordinación de alto nivel (asignar zonas, decidir qué buscar) sigue siendo centralizada, humana o inexistente.

### Cited Findings
**Enjambres en entornos naturales o al aire libre**
- Zhou, Wen, Wang, Gao, Li, Wang, Yang, Lu, Cao, Xu, Gao (2022), «Swarm of micro flying robots in the wild», *Science Robotics* 7(66), eabm5954, doi:10.1126/scirobotics.abm5954 (ZJU FAST Lab) — [curso: A15b](https://doi.org/10.1126/scirobotics.abm5954).
  - 10 drones del tamaño de la palma de la mano, con cámaras estéreo y ordenador a bordo, atraviesan un bosque de bambú con huecos de menos de unos 30 cm y mantienen la formación entre arbustos, árboles y dos pilares — [AAAS, nota de prensa](https://www.aaas.org/news/flight-planning-system-lets-tiny-drones-swarm-dense-forests-and-busy-airspace) [búsqueda].
  - Sin GPS, sin captura de movimiento y sin mapas previos: percepción, localización, planificación y control a bordo; el planificador resuelve eficiencia de vuelo, obstáculos, colisiones entre robots, factibilidad dinámica y coordinación — [registro del artículo](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_proquest_miscellaneous_2660099619) [búsqueda].
  - Experimentos adicionales: seguir y filmar a una persona y un ensayo de «tráfico denso» con cruces entre drones — [AAAS](https://www.aaas.org/news/flight-planning-system-lets-tiny-drones-swarm-dense-forests-and-busy-airspace) [búsqueda].
  - Enrica Soria (EPFL, ajena al trabajo) lo calificó como la primera vez que un enjambre de drones vuela con éxito al aire libre en un entorno no estructurado — [Gulf News/AFP](https://gulfnews.com/technology/drone-swarms-can-now-fly-autonomously-through-thick-forest-1.1651724605131) [búsqueda].
  - Datos de simulación y vuelo real, PCB, planos y código de detección y de corrección de deriva publicados en Zenodo — [Zenodo 5804079](https://zenodo.org/records/5804079) [búsqueda].
- Vásárhelyi, Virágh, Somorjai, Nepusz, Eiben, Vicsek (2018), «Optimized flocking of autonomous drones in confined environments», *Science Robotics* 3(20), eaat3536 — [doi](https://doi.org/10.1126/scirobotics.aat3536) [curso: A15b].
  - 30 drones al aire libre, sin control central, con un modelo de bandada cuyos parámetros se ajustan por optimización evolutiva; los autores lo describen como el mayor sistema aéreo exterior sin control central publicado hasta entonces con bandada y evitación colectiva de colisiones y objetos — [real.mtak.hu](https://real.mtak.hu/83675/) [búsqueda].
  - Según la página del grupo, a 8 m/s en entornos «confinados» representados por paredes y obstáculos virtuales GPS (no obstáculos físicos) — [hal.elte.hu](https://hal.elte.hu/drones/scirob2018.html) [búsqueda].
  - Registros de cuatro vuelos de 30 drones en Dryad/Zenodo — [Zenodo 4983910](https://zenodo.org/record/4983910) [búsqueda].
- Soria, Schiano, Floreano (2021), «Predictive control of aerial swarms in cluttered environments», *Nature Machine Intelligence* 3, 545–554 (EPFL LIS) — [nature.com](https://www.nature.com/articles/s42256-021-00341-y) [búsqueda].
  - Control predictivo que mete los principios locales de los campos de potencial en una función objetivo con la dinámica de los agentes; mejora velocidad, orden y seguridad, es independiente de la disposición del entorno y escala con la velocidad y la distancia entre agentes; validado con **5 cuadricópteros** en un entorno **interior** con obstáculos reales — [EPFL Infoscience](https://infoscience.epfl.ch/record/285697) [búsqueda].
- McGuire, De Wagter, Tuyls, Kappen, de Croon (2019), «Minimal navigation solution for a swarm of tiny flying robots to explore an unknown environment», *Science Robotics* 4(35), eaaw9710, doi:10.1126/scirobotics.aaw9710 (TU Delft MAVLab) — [TU Delft](https://research.tudelft.nl/en/publications/minimal-navigation-solution-for-a-swarm-of-tiny-flying-robots-to-/) [búsqueda].
  - *Swarm gradient bug algorithm* (SGBA): odometría visual y seguimiento de paredes para los obstáculos, comunicación entre drones para evitar colisiones y repartirse la búsqueda, y vuelta a casa por gradiente hacia una baliza; con cuadricópteros comerciales de 33 g, porque SLAM «es aún demasiado exigente en recursos» — [TU Delft](https://research.tudelft.nl/en/publications/minimal-navigation-solution-for-a-swarm-of-tiny-flying-robots-to-/) [búsqueda].
  - 6 drones exploraron en 6 minutos alrededor del 80 % de las habitaciones abiertas de un edificio — [Universidad de Liverpool, nota de prensa](https://news.liverpool.ac.uk/2019/10/23/swarm-of-tiny-insect-inspired-drones-explores-unknown-environments/) [búsqueda].

**Interiores, a escala, y resultados 2024–2026**
- Crazyswarm (Preiss, Hönig, Sukhatme, Ayanian, ICRA 2017): hasta 49 microdrones en formación densa en interiores, con captura de movimiento, la mayor parte del cálculo a bordo y menos de 2 cm de error medio de posición — [doi](https://doi.org/10.1109/ICRA.2017.7989376) [curso: A15b].
- Toumieh y Floreano (2024), «High-speed motion planning for aerial swarms in unknown and cluttered environments», *IEEE T-RO* 40, 3642–3656: planificador descentralizado y síncrono (HDSM) que tiene en cuenta explícitamente lo no descubierto del entorno; frente a cuatro métodos recientes, 100 % de éxito, velocidad de vuelo un 97 % mayor y tiempo de vuelo un 50 % menor; validado con Crazyflie como prueba de concepto — [doi](https://doi.org/10.1109/TRO.2024.3429193), [arXiv:2402.19033](https://arxiv.org/abs/2402.19033) [búsqueda].
- Hou et al., Primitive-Swarm (ZJU FAST Lab, arXiv:2502.16887): planificador descentralizado y asíncrono con una biblioteca de primitivas de tiempo mínimo; simulación en tiempo real de **hasta 1000 drones**; experimentos reales con cuadricópteros cuyo número no aparece en el resumen; el repositorio público lanza un enjambre de 20 en simulación — [arXiv](https://arxiv.org/abs/2502.16887) [búsqueda]. La aceptación en T-RO 2025 solo la afirma un resumen secundario (sin verificar).
- Chiu, Huang, Ge, Sukhatme, LEARN (arXiv:2511.17765, noviembre de 2025, **preprint**): RL con guía de seguridad en dos etapas, sensores ToF de baja resolución y una política compacta con atención; **6 Crazyflie** con todo a bordo, en interiores y exteriores, hasta **2,0 m/s**, por huecos de 0,2 m, sin ajuste en real; 24 drones en simulación — [arXiv](https://arxiv.org/abs/2511.17765) [búsqueda].
- Quinn, Molloy, Šiljak (arXiv:2505.00442, **preprint** aceptado en congreso según el buscador): enjambres autoorganizados con osciladores acoplados, sin control central; en hardware, grupos de drones que se sincronizan en menos de un par de segundos — [arXiv](https://arxiv.org/abs/2505.00442) [búsqueda].
- Tran y Bradley (arXiv:2611.01081, **preprint** de noviembre de 2026): verificación descentralizada de colisiones en tiempo de ejecución desplegada en un enjambre al aire libre; el despliegue real sacó a la luz problemas que la simulación no había mostrado — [arXiv](https://arxiv.org/abs/2611.01081) [búsqueda].
- MRS Drone (CTU Praga, arXiv:2306.07229): plataforma modular para sistemas multi-robot aéreos totalmente descentralizados; sus autores llaman a llevar estos sistemas al mundo real «un problema de larga data» — [arXiv](https://arxiv.org/abs/2306.07229) [búsqueda].
- T-STAR (Durham, *IEEE T-ITS*, septiembre de 2025): coordinación en tiempo real de enjambres probada solo en simulación y laboratorio; los ensayos exteriores son plan de futuro — [TechXplore](https://techxplore.com/news/2025-09-scientists-drone-swarm-technology.html) [búsqueda].

**Programas con muchos robots y un humano: DARPA OFFSET y SubT**
- OFFSET, ejercicio final FX-6 (noviembre de 2021, Fort Campbell, instalación urbana Cassidy CACTF): Adams et al., «Can a single human supervise a swarm of 100 heterogeneous robots?», *IEEE Transactions on Field Robotics*, concluye que **una persona puede desplegar un enjambre de 100 robots heterogéneos** en misiones reales — [IEEE Xplore](https://ieeexplore.ieee.org/document/10757435/), [arXiv:2308.00102](https://arxiv.org/abs/2308.00102) [búsqueda].
  - Otro artículo del mismo evento (sistema de mando RISE) cuenta **174 plataformas, 84 aéreas y 90 terrestres**, con un único usuario, y plantea FX-6 como prueba de un operador con más de 150 vehículos — [arXiv:2304.07651](https://arxiv.org/abs/2304.07651) [búsqueda]. Las cifras varían según la fuente; el «100» es el del estudio revisado por pares.
  - DARPA describe FX-6 como el último experimento de campo, con enjambres autónomos aéreos y terrestres — [DARPA](https://www.darpa.mil/news/2021/offset-swarms-take-flight) [búsqueda].
- DARPA SubT, final (septiembre de 2021): CERBERUS y CSIRO Data61 empatan a 23 puntos; CERBERUS gana el desempate — [DARPA](https://www.darpa.mil/news/2021/subterranean-challenge-winners) [curso: A15b].
  - CERBERUS: 40 objetos escondidos, 60 minutos y un único supervisor humano; ganó con **cuatro cuadrúpedos ANYmal C**; **el robot aéreo se aterrizó a mano y no volvió a desplegarse**; desplegaron 3 de sus 8 repetidores de radio y dejaron que los robots salieran del alcance un tiempo limitado; las poses de cada robot se refinan con una optimización **centralizada** del mapa multi-robot — [Tranzatto et al., arXiv:2207.04914 (preprint)](https://arxiv.org/abs/2207.04914) [curso: A15b; búsqueda].
  - CSIRO Data61: SLAM multiagente descentralizado en cada robot, terrestre o aéreo, con comunicación entre pares; pasaron de construir una red de comunicaciones a confiar en la autonomía de cada robot — [Hudson et al., *Field Robotics* 2, 2022](https://doi.org/10.55417/fr.2022021) [curso: A15b].
  - CoSTAR (NeBula): razonamiento y decisión en el espacio de beliefs, descentralizado — [Agha et al., arXiv:2103.11470](https://arxiv.org/abs/2103.11470) [curso: A15b].

### Inferences
- Escala real frente a simulación: 1000 drones en simulación (Primitive-Swarm), 128 en simulación con RL (Batra, §3) y miles en simuladores JAX (§3), frente a 5–30 drones reales en los artículos académicos de referencia. El salto de un orden de magnitud o más entre simulación y vuelo real es la norma.
- «Descentralizado» casi siempre significa planificación y control locales con información de vecinos (trayectorias difundidas, distancias relativas). La asignación de tareas y la decisión de qué buscar no aparecen en los enjambres de bosque o de bandada; en SubT y OFFSET las ponía un humano o un planificador central.
- Los drones fueron los más frágiles en SubT: el ganador dejó su dron en tierra. Para búsqueda en interiores o bajo tierra, la parte aérea de un equipo heterogéneo sigue siendo un punto débil, no una solución dada.
- Ninguno de los enjambres reales verificados aquí mantiene un belief compartido sobre un objetivo oculto (búsqueda probabilística). El más cercano es SGBA (exploración con baliza, sin belief), y la exploración de RACER (§2) es de cobertura, no de búsqueda de objetivos.

### Gaps
- Velocidad máxima y diseño de comunicaciones (red, ancho de banda, localización relativa) de Zhou et al. 2022: no aparecen en los resúmenes consultados; hay que leer el artículo o el Zenodo.
- Soria, Schiano, Floreano, «Distributed predictive drone swarms in cluttered environments» (*IEEE RA-L*, 2022): un resumen del buscador le atribuye un enjambre de 16 drones, pero no pude confirmar si son reales o simulados — [PDF EPFL](https://infoscience.epfl.ch/record/289279/files/soria_dmpc_2021.pdf) sin leer.
- No encontré con una búsqueda un artículo de *Science Robotics* de 2025–2026 con un enjambre descentralizado al aire libre; el cupo de búsquedas se agotó antes de buscar por laboratorio (FAST Lab, HKUST Aerial Robotics, HKU MaRS, MRS-CTU, UZH RPG, GRASP). Candidatos sin verificar: trabajos de ZJU/HKU 2024–2026 con enjambres más grandes, la manipulación cooperativa de cargas con varios cuadricópteros (ETH/TU Delft), y vuelo en enjambre con políticas aprendidas por física diferenciable (SJTU, *Nature Machine Intelligence* 2025).
- Enjambres comerciales y militares de 2024–2026 (espectáculos de luces con miles de drones, «swarming» en Ucrania): no verificados. Los espectáculos son coreografías precalculadas con control centralizado, no autonomía de enjambre; ojo con usarlos como evidencia de autonomía.
- Detalles de carga de trabajo del operador en OFFSET más allá de la cifra del 3 % (§6).

## 2. Búsqueda y exploración multi-robot bajo incertidumbre: Dec-POMDP, beliefs compartidos, búsqueda bayesiana distribuida, exploración con comunicación limitada y percepción colaborativa activa

### Takeaway
La teoría está clara y es pesimista: resolver un Dec-POMDP de horizonte finito es NEXP-completo y no existe un belief común sin comunicación perfecta. La práctica que funciona en robots usa aproximaciones: planificación descentralizada con comunicación intermitente (Dec-MCTS, CBBA, consenso), exploración de cobertura con reparto por pares (RACER) y percepción colaborativa que decide qué partes del mapa enviar (Where2comm). La búsqueda cooperativa con beliefs explícitos sobre un objetivo, con varios drones reales y resultados cuantitativos publicados, sigue sin aparecer.

### Cited Findings
**Teoría**
- Decidir si existe una política conjunta con recompensa total de al menos K es **NEXP-completo** para horizonte finito y dos o más agentes (Bernstein, Givan, Immerman, Zilberstein 2002, *Mathematics of Operations Research* 27(4), 819–840) — [doi](https://doi.org/10.1287/moor.27.4.819.297) [curso: A15a].
- Texto de referencia: Oliehoek y Amato (2016), *A Concise Introduction to Decentralized POMDPs*, Springer — [doi](https://doi.org/10.1007/978-3-319-28929-8) [curso: A15a].
- Revisión de POMDP en robótica: Lauri, Hsu, Pajarinen (2023), *IEEE T-RO* 39(1), 21–40 — [doi](https://doi.org/10.1109/TRO.2022.3200138) [curso].
- Lauri, Pajarinen, Peters (2020), «Multi-agent active information gathering in discrete and continuous-state decentralized POMDPs by policy graph improvement», *JAAMAS* 34(2): la recogida de información como Dec-POMDP con recompensa **no lineal** sobre el belief (p. ej., entropía de Shannon negativa); si la recompensa es convexa, la función de valor de horizonte finito también lo es; primer algoritmo *anytime* heurístico para estos problemas, extendido a estado continuo con filtros de partículas; dominios: seguimiento descentralizado de objetivos, planificación de muestreos científicos y localización de fuentes de señal — [Springer](https://link.springer.com/10.1007/s10458-020-09467-6), [Tampere University](https://researchportal.tuni.fi/en/publications/multi-agent-active-information-gathering-in-discrete-and-continuo/) [búsqueda].
- Lauri y Oliehoek (NeurIPS 2020), «Multi-agent active perception with prediction rewards»: percepción activa como Dec-POMDP con una recompensa de predicción centralizada y convexa — [NeurIPS](https://neurips.cc/virtual/2020/poster/18762) [búsqueda].

**Planificación descentralizada con comunicación intermitente**
- Dec-MCTS (Best, Cliff, Patten, Mettu, Fitch 2019, *IJRR* 38(2–3), 316–337): cada robot mantiene una distribución sobre planes en el espacio de acciones conjuntas y envía de vez en cuando una versión comprimida de su árbol; con comunicación intermitente se compara bien con un MCTS centralizado; probado en percepción activa multi-robot — [doi](https://doi.org/10.1177/0278364918755924) [curso: A15b].
- CBBA, subastas descentralizadas basadas en consenso para asignar tareas (Choi, Brunet, How 2009, *IEEE T-RO* 25(4), 912–926) — [doi](https://doi.org/10.1109/TRO.2009.2022423) [curso: A15b].
- Consenso en sistemas multiagente en red (Olfati-Saber, Fax, Murray 2007, *Proc. IEEE* 95(1), 215–233), la base de la fusión distribuida de estimaciones — [doi](https://doi.org/10.1109/JPROC.2006.887293) [curso: A15b].

**Exploración con comunicación limitada, en real**
- RACER (Zhou, Xu, Shen 2023, *IEEE T-RO* 39(3), 1816–1835, HKUST): exploración colaborativa con varios UAV usando una interacción por pares sobre una descomposición del espacio en rejilla jerárquica (hgrid), comunicación **asíncrona y limitada**, y reparto de carga como un problema de rutas con capacidad (CVRP); termina antes que métodos centralizados y descentralizados previos y rinde de forma más consistente con comunicación restringida; afirma ser la primera exploración colaborativa **totalmente descentralizada** con varios UAV en el mundo real — [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10038280), [arXiv:2209.08533](https://arxiv.org/abs/2209.08533) [búsqueda].
- SubT (ver §1): el equipo ganador dejó salir a los robots del alcance de la radio a propósito; CSIRO pasó de construir una red a confiar en la autonomía de cada robot — [Tranzatto et al.](https://arxiv.org/abs/2207.04914), [Hudson et al.](https://doi.org/10.55417/fr.2022021) [curso: A15b].
- SGBA (§1): exploración con microdrones de 33 g sin SLAM, comunicación mínima entre drones y vuelta por gradiente — [TU Delft](https://research.tudelft.nl/en/publications/minimal-navigation-solution-for-a-swarm-of-tiny-flying-robots-to-/) [búsqueda].

**Percepción colaborativa: qué enviar**
- Where2comm (Hu, Fang, Lei, Zhong, Chen, NeurIPS 2022): cada agente calcula un mapa espacial de confianza que puntúa qué regiones le son útiles a los demás y decide con él qué enviar, a quién y cómo fusionar lo recibido; en OPV2V usa **más de 100 000 veces menos volumen de comunicación** y aun así supera a DiscoNet y V2X-ViT; se evalúa en detección 3D en DAIR-V2X, V2X-Sim, OPV2V y en **CoPerception-UAVs**, un conjunto de datos con drones creado por los autores — [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1f5c5cd01b864d53cc5fa0a3472e152e-Abstract-Conference.html) [búsqueda].

### Inferences
- Para la tesis, la forma precisa del problema es un Dec-POMDP con recompensa sobre el belief (tipo Lauri et al. 2020 o Lauri y Oliehoek 2020): la búsqueda de un objetivo es recogida de información. Lo que esos trabajos resuelven con planificación sobre grafos de políticas, en problemas pequeños, es lo que un *world model* por dron con mensajes aprendidos podría aproximar a escala. Esa conexión explícita (Dec-POMDP de recogida de información ↔ world models multiagente) no apareció en lo buscado.
- Where2comm da la plantilla de «qué compartir»: no observaciones crudas ni el belief entero, sino la parte del belief que reduce la incertidumbre del receptor. Trasladado a búsqueda: mensajes que codifican dónde «ya se miró y no estaba», ponderados por su utilidad para el otro.
- Experimento del propio curso (no es literatura; `temas/A15a_marl`, script `figuras_a15a.py`, rejilla 12 × 12, tres drones, detección 0,7): con mensajes de hace 10 pasos la probabilidad de detección baja a 0,880 y el solapamiento de zonas miradas sube de 0,36 a 0,66. Ilustra por qué el retraso de los mensajes importa más que su contenido.
- El curso (tema A15a, noviembre de 2026) concluyó que no hay búsqueda cooperativa con belief y varios drones reales con resultados publicados con números; en esta sesión no encontré nada que lo contradiga, aunque la búsqueda fue limitada.

### Gaps
- Búsqueda bayesiana distribuida clásica (p. ej., Bourgault, Furukawa, Durrant-Whyte, «optimal search» y búsqueda coordinada con UAV, 2003–2006; teoría de la búsqueda de Stone): sin verificar en esta sesión.
- SLAM colaborativo descentralizado para drones (Kimera-Multi, Swarm-SLAM, D2SLAM, Omni-swarm): sin verificar; son la base práctica de «compartir mapas».
- Exploración multiagente aprendida (p. ej., MARL para exploración visual cooperativa en Habitat): sin verificar.
- Si CoPerception-UAVs es simulado (y con qué simulador) no consta en el resumen consultado.

## 3. MARL para drones: resultados sim-to-real en plataformas multidron reales, benchmarks y lo que falta entre ambos

### Takeaway
Los resultados reales de MARL con drones (2021–2026) son de evitar colisiones y navegar en formación, perseguir y competir en carreras, con 2 a 8 Crazyflie reales (6 al aire libre en el mejor caso, preprint) frente a 24–128 en simulación. Lo que transfiere comparte parámetros, observa a pocos vecinos, no intercambia mensajes en cada paso y cabe en un microcontrolador. Los simuladores masivos en GPU (OmniDrones, Aerial Gym, Crazyflow en JAX) ya permiten millones de pasos por segundo; falta modelar la comunicación real, la observabilidad parcial de sensores reales y tareas de búsqueda con belief.

### Cited Findings
**Resultados en drones reales**
- Batra, Huang, Petrenko, Kumar, Molchanov, Sukhatme (CoRL 2021, PMLR 164, 576–586, USC): políticas totalmente descentralizadas, sin coordinador central; en simulación, bandada, formaciones, evitación de colisiones y persecución-evasión; transferencia **sin ajuste (zero-shot)** a cuadricópteros reales en mantenimiento de posición e intercambio de objetivos — [PMLR](https://proceedings.mlr.press/v164/batra22a.html) [búsqueda]. Hasta 128 drones en simulación y hasta 8 Crazyflie reales, con una política de unos 10³ parámetros a 500 Hz en el microcontrolador; descartan los métodos con varios mensajes por paso por ser «prohibitivamente caros» en el Crazyflie — [arXiv:2109.07735](https://arxiv.org/abs/2109.07735) [curso: A15a].
- Huang, Yang, Krupani, Şenbaşlar, Batra, Sukhatme (ICRA 2024, 300–306): RL de extremo a extremo con atención; 32 drones con un 80 % de densidad de obstáculos en simulación y **8 reales con un 20 %**; huecos de 0,15 m con drones de 0,05 m de radio — [doi](https://doi.org/10.1109/ICRA57147.2024.10611499) [curso: A15a].
- Chen, Yu, Li, Tang, Ji, Yang, Xu, Yang, Wang (2025), «Online planning for multi-UAV pursuit-evasion in unknown environments using deep reinforcement learning», *IEEE RA-L* 10(8), 8196–8203 (Tsinghua): MARL que da empuje colectivo y velocidades angulares; modelo dinámico calibrado e integrado en el entrenamiento y un refinado de la recompensa en dos etapas; **solo la variante de dos etapas se despliega con éxito en real**, con una captura parecida a la simulada; Crazyflie reales sin ajuste; captura cercana al 100 % en cuatro escenarios simulados no vistos — [doi](https://doi.org/10.1109/LRA.2025.3583620), [arXiv:2409.15866](https://arxiv.org/abs/2409.15866) [curso: A15a; búsqueda].
- Kouzeghar et al. (arXiv:2303.01799, 2023): variante de MADDPG para persecución de varios objetivos con un enjambre heterogéneo descentralizado, validada en un sistema real con Crazyflie — [arXiv](https://arxiv.org/abs/2303.01799) [búsqueda].
- Llanes, Williams, Jensen, Coogan (Georgia Tech): MAPPO para persecución-evasión con defensa de objetivo; sim-to-real comprobado en un escenario 2 contra 2 con Crazyflie — [PDF](https://coogan.ece.gatech.edu/papers/pdf/llanes2026marl.pdf) [búsqueda]; fecha y revista sin verificar.
- Wang, Zhou, Feng, Mei, Chen, Li (arXiv:2409.16720, **preprint**), «Dashing for the golden snitch»: PPO con entrenamiento centralizado; dos cuadricópteros reales a 13,65 m/s con todo el cómputo a bordo — [arXiv](https://arxiv.org/abs/2409.16720) [curso: A15a].
- Geles, Bauersfeld, Wulfmeier, Scaramuzza (arXiv:2605.22748, **preprint** de 2026): *self-play* en liga, modelando la estela entre drones; según su resumen, superan a un piloto campeón en carreras con varios drones a más de 22 m/s y reducen a la mitad las colisiones frente a alternativas de un solo agente — [arXiv](https://arxiv.org/abs/2605.22748) [curso: A15a].
- LEARN (§1, **preprint**): 6 Crazyflie, interiores y exteriores, 2,0 m/s, sin ajuste — [arXiv:2511.17765](https://arxiv.org/abs/2511.17765) [búsqueda].

**Benchmarks y simuladores**
- gym-pybullet-drones (Panerati, Zheng, Zhou, Xu, Prorok, Schoellig, IROS 2021, 7512–7519): entorno Gym multiagente con física PyBullet; el curso midió 4032 pasos/s con un dron en CPU — [doi](https://doi.org/10.1109/IROS51168.2021.9635857) [curso: B1/B6].
- OmniDrones (Xu, Gao, Yu, Zhang, Wu, Wang 2024, *IEEE RA-L* 9(3), 2838–2844): sobre Isaac Sim; 4 modelos de dron, 5 modalidades de sensor, 4 modos de control y más de 10 tareas, incluidas tareas multiagente (transporte cooperativo de carga, plataformas); su repositorio avisa de que esta versión es «difícil de mantener» — [doi](https://doi.org/10.1109/LRA.2024.3356168) [curso: B1/B6]; [GitHub](https://github.com/btx0424/OmniDrones) [búsqueda].
- Aerial Gym Simulator (Kulkarni, Rehberg, Alexis 2025, *IEEE RA-L* 10(4), 4093–4100): 4,43 millones de pasos de física por segundo con 2¹⁶ drones en una RTX 3090, medidos por sus autores — [doi](https://doi.org/10.1109/LRA.2025.3548507) [curso: B1/B6].
- Learning to Fly in Seconds (Eschmann, Albani, Loianno 2024, *IEEE RA-L* 9(7), 6336–6343) — [doi](https://doi.org/10.1109/LRA.2024.3396025) [curso: B6].
- VMAS (Bettini, Kortvelesy, Blumenkamp, Prorok, Cambridge): simulador 2D vectorizado en PyTorch con escenarios multi-robot, comunicación entre agentes y sensores configurables; compatible con RLlib, TorchRL y BenchMARL — [arXiv:2207.03530](https://arxiv.org/abs/2207.03530), [GitHub](https://github.com/proroklab/VectorizedMultiAgentSimulator) [búsqueda].
- BenchMARL (Bettini, Prorok, Moens): biblioteca para comparar algoritmos MARL de forma estandarizada; comparación inicial de 9 algoritmos en 3 tareas de VMAS — [arXiv:2312.01472](https://arxiv.org/abs/2312.01472) [búsqueda].
- JaxMARL (Rutherford et al., NeurIPS 2024, Datasets and Benchmarks): MPE, Overcooked, Multi-Agent Brax, Hanabi y SMAX (SMAC reimplementado en JAX sin StarCraft II); hasta **12 500×** más rápido por ejecución que los enfoques «convencionales» según la v4 de arXiv (la versión de taller de 2023 decía 1400×) — [arXiv:2311.10090](https://arxiv.org/abs/2311.10090), [NeurIPS 2024](https://nips.cc/virtual/2024/poster/97649) [búsqueda; curso: A15a].
- Crazyflow (Schuck, Rath, Hua, Goudar, Zhou, Schoellig, arXiv:2606.01478, **preprint** de junio de 2026): simulador de drones en JAX, diferenciable y paralelo en GPU; miles de enjambres de 4000 drones; las cifras de rendimiento no coinciden entre fuentes: ~900 millones de pasos/s de pico en una GPU de consumo según el artículo, cerca de 100 millones con 1 millón de entornos según PyPI — [arXiv](https://arxiv.org/abs/2606.01478), [PyPI](https://pypi.org/project/crazyflow/0.0.2/) [búsqueda].
- «UWB Meets Crazyflow: simulating degraded feedback at scale for aerial robotics» (arXiv:2610.08225, **preprint** de octubre de 2026): añade a Crazyflow medidas UWB e IMU con un EKF; el pipeline reduce el rendimiento en GPU en torno a un 20 % — [arXiv](https://arxiv.org/abs/2610.08225) [búsqueda].
- MuJoCo-Drones-Gym (arXiv:2606.08039, **preprint**): simulador multidron acelerado en GPU para control y RL; solo comprobado el título — [arXiv](https://arxiv.org/abs/2606.08039) [búsqueda].
- POPGym (Morad, Kortvelesy, Bettini, Liwicki, Prorok, ICLR 2023): benchmark de RL parcialmente observable — [arXiv:2303.01859](https://arxiv.org/abs/2303.01859) [curso].

**Lo que dicen los propios benchmarks de MARL**
- SMACv2 (Ellis et al., NeurIPS 2023): «una política de lazo abierto condicionada solo al paso de tiempo puede lograr tasas de victoria no triviales en muchos escenarios de SMAC», es decir, el benchmark más usado apenas exigía observar ni razonar bajo observabilidad parcial — [arXiv:2212.07489](https://arxiv.org/abs/2212.07489) [curso: A15a]; MAPPO rinde sorprendentemente bien en juegos cooperativos (Yu et al., NeurIPS 2022) — [arXiv:2103.01955](https://arxiv.org/abs/2103.01955) [curso: A15a]; el aprendizaje independiente basta en SMAC (Schroeder de Witt et al. 2020, preprint) — [arXiv:2011.09533](https://arxiv.org/abs/2011.09533) [curso: A15a].

### Inferences
- El patrón de lo que transfiere (parámetros compartidos, pocos vecinos, sin mensajes por paso, política diminuta) es exactamente lo contrario de lo que la tesis quiere estudiar (beliefs por dron, mensajes, world models). Esa distancia es la oportunidad, pero también el riesgo: hay que demostrar que el belief y la comunicación aportan algo medible en real.
- Las tareas reales publicadas son reactivas (colisiones, persecución con el objetivo visible, carreras). Ninguna exige memoria larga ni belief sobre algo no observado; los benchmarks de MARL más usados (SMAC, MPE, Overcooked) tampoco son de robótica con sensores reales.
- La infraestructura para un doctorando que programa en JAX ya existe y es reciente: JaxMARL para algoritmos, Crazyflow para la física del Crazyflie, y desde octubre de 2026 un modelo de UWB/IMU degradado. Lo que falta es un modelo de **canal de radio** (retardo, pérdidas, ancho de banda, alcance) y de **sensores parciales** (cámara, ToF) integrado en ese ecosistema; sería una contribución de infraestructura útil y citable.
- La cadena de laboratorio realista es Crazyflie: la usan Batra, Huang, Chen, Kouzeghar, Llanes y LEARN, y tiene simulador en JAX. Encaja con la restricción de no volar drones caros.

### Gaps
- Resultados reales de MARL con tareas multiagente de OmniDrones (transporte cooperativo) y con Isaac Lab: sin verificar.
- MARL real con drones medianos al aire libre (no Crazyflie) y con más de 10 unidades: no encontrado.
- No se verificó si VMAS se publicó en DARS 2022 ni la revista de BenchMARL.

## 4. Comunicación: comunicación aprendida, límites de ancho de banda y latencia, qué compartir y robustez ante pérdidas

### Takeaway
La comunicación aprendida (DIAL, CommNet, TarMAC) nació en juegos con canales perfectos; en drones reales el coste de enviar mensajes en cada paso es prohibitivo y las implementaciones que vuelan apenas se comunican. La pregunta de «qué compartir» tiene respuestas parciales: mapas de confianza espacial (Where2comm, 100 000× menos datos) y mensajes latentes entre world models (CoDreamer, solo en simulación). La robustez a mensajes adversarios o erróneos se ha estudiado en simulación; la robustez a retrasos y pérdidas reales casi no tiene resultados con drones.

### Cited Findings
- Comunicación aprendida: DIAL/RIAL (Foerster, Assael, de Freitas, Whiteson, NeurIPS 2016) — [arXiv:1605.06676](https://arxiv.org/abs/1605.06676); CommNet (Sukhbaatar, Szlam, Fergus, NeurIPS 2016) — [arXiv:1605.07736](https://arxiv.org/abs/1605.07736); TarMAC, comunicación dirigida con atención (Das et al., ICML 2019) — [arXiv:1810.11187](https://arxiv.org/abs/1810.11187) [curso: A15a].
- Coste real: Batra et al. descartan métodos con varios mensajes por paso por ser prohibitivos en un Crazyflie con controladores a 500 Hz — [arXiv:2109.07735](https://arxiv.org/abs/2109.07735) [curso: A15a].
- Qué compartir en percepción: Where2comm envía solo las regiones que su mapa de confianza marca como útiles; más de 100 000× menos volumen en OPV2V con mejor detección que DiscoNet y V2X-ViT — [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1f5c5cd01b864d53cc5fa0a3472e152e-Abstract-Conference.html) [búsqueda].
- Qué compartir en un world model: CoDreamer (Toledo y Prorok, arXiv:2406.13600, taller CoCoMARL de RLC 2024, **preprint/taller**) extiende Dreamer a varios agentes con GNN y comunicación en dos niveles: dentro de los world models, para modelar mejor el entorno, y dentro de las políticas, para cooperar; los world models aprenden una comunicación anclada al entorno y no a la política; afirman superar a una aplicación ingenua de Dreamer en varios entornos multiagente — [arXiv](https://arxiv.org/abs/2406.13600) [búsqueda].
- Exploración con comunicación asíncrona y limitada en real: RACER rinde de forma más consistente con comunicación restringida (§2) — [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10038280) [búsqueda].
- Robustez ante mensajes falsos: un solo agente egoísta aprende comunicación muy manipuladora que le permite superar con mucho a un equipo cooperativo (Blumenkamp y Prorok, CoRL 2020) — [arXiv:2008.02616](https://arxiv.org/abs/2008.02616); filtrado de mensajes con procesos gaussianos que estima la confianza en cada compañero (Mitchell, Blumenkamp, Prorok, **preprint** 2020) — [arXiv:2012.00508](https://arxiv.org/abs/2012.00508) [curso: A15b].
- Enlace bajo interferencia (contexto militar, sobre todo drones individuales): según el CSIS, la navegación autónoma quita la dependencia del «constant manual control and stable communications», ambos «vulnerable to electronic warfare»; y concluye que «modern unmanned systems in Ukraine are not yet fully autonomous» — [CSIS, marzo de 2025](https://www.csis.org/analysis/ukraines-future-vision-and-current-capabilities-waging-ai-enabled-autonomous-warfare) [curso: R1b].
- Simular la degradación a escala empieza a ser posible en JAX: UWB e IMU con EKF dentro de Crazyflow, con ~20 % de coste en rendimiento (**preprint**) — [arXiv:2610.08225](https://arxiv.org/abs/2610.08225) [búsqueda].

### Inferences
- Para la tesis, «qué compartir» tiene tres candidatos con soporte en la literatura: observaciones (caro, lo que Where2comm evita), beliefs o mapas comprimidos (Where2comm, mapas de SubT) y estados latentes de un world model (CoDreamer). Falta compararlos con un canal realista (retraso, pérdidas, ancho de banda) y en una tarea de búsqueda; esa comparación sería una contribución clara.
- Un mensaje es una medida con su propio modelo de sensor (retraso, fiabilidad del emisor): fundirlo en el belief propio como un filtro bayesiano con un modelo por compañero une la robustez a adversarios (Mitchell et al.) con la robustez a retrasos y pérdidas. Es una formulación natural para un doctorando con base en POMDP.
- Los resultados de comunicación aprendida casi nunca se miden en bits por segundo, ni con latencia o pérdidas de una radio real. Cuantificarlo (p. ej., cuánto rendimiento de búsqueda por kbit/s) acercaría el MARL a la ingeniería de comunicaciones.

### Gaps
- GNN descentralizadas desplegadas en robots reales (Blumenkamp, Morad, Gielis, Li, Prorok, ICRA 2022; Tolstaya et al. CoRL 2019; Li, Gama, Ribeiro, Prorok IROS 2020): no verificadas en esta sesión (el cupo de búsquedas se agotó justo en esa consulta).
- Revisiones recientes de MARL con comunicación (2022–2025) y sus problemas abiertos: sin verificar.
- Cifras de ancho de banda y latencia de radios reales de enjambre (Crazyradio, UWB, malla Wi-Fi, LoRa): sin verificar aquí.
- «Dreaming of Others: latent teammate modeling in world models for MARL» ([arXiv:2605.31361](https://arxiv.org/abs/2605.31361)) y «Dreamer-CPC: message learning with world models for decentralized MARL» ([arXiv:2607.19809](https://arxiv.org/abs/2607.19809)), preprints de 2026: solo comprobados los títulos, contenido sin verificar. Son competencia directa si la tesis va por world models multiagente con mensajes.
- Un resumen del buscador atribuye a Zeng y Zhang (RLC 2025) la afirmación de que aprender world models multiagente de forma independiente, sin comunicación explícita, da políticas ineficaces — [RLJ](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_103.pdf); autoría y frase sin verificar.

## 5. Equipos heterogéneos (ala fija + multirrotor, aire + tierra, aire + mar) para SAR, incendios y entornos marítimos; ad hoc teamwork con compañeros desconocidos

### Takeaway
Los equipos heterogéneos reales verificados son aire + tierra en programas DARPA (OFFSET: 84 aéreos + 90 terrestres; SubT: cuadrúpedos, ruedas y drones), y en ellos el dron fue a menudo la pieza menos fiable. El *ad hoc teamwork* y la coordinación sin acuerdo previo (other-play, Fictitious Co-Play) están maduros en juegos (Hanabi, Overcooked) y sin trasladar a drones. No pude verificar en esta sesión despliegues heterogéneos para incendios o rescate marítimo.

### Cited Findings
- OFFSET FX-6: un único usuario con 174 plataformas, 84 aéreas y 90 terrestres (RISE) — [arXiv:2304.07651](https://arxiv.org/abs/2304.07651) [búsqueda]; estudio revisado: 100 robots heterogéneos con una persona — [IEEE Xplore](https://ieeexplore.ieee.org/document/10757435/) [búsqueda].
- CSIRO Data61 en SubT: plataformas terrestres y aéreas heterogéneas con «sensado homogéneo», según el título, y SLAM descentralizado — [Hudson et al., *Field Robotics* 2022](https://doi.org/10.55417/fr.2022021) [curso: A15b].
- CERBERUS en SubT: robots con patas y aéreos; en la final el aéreo se aterrizó a mano y no volvió a desplegarse — [arXiv:2207.04914](https://arxiv.org/abs/2207.04914) [curso: A15b].
- Persecución multiobjetivo con un enjambre de UAV **heterogéneo** descentralizado entrenado con MARL, validado en Crazyflie — [Kouzeghar et al., arXiv:2303.01799](https://arxiv.org/abs/2303.01799) [búsqueda].
- *Ad hoc teamwork*: diseñar agentes que colaboren con compañeros nuevos sin coordinación previa (Stone, Kaminka, Kraus, Rosenschein, AAAI 2010) — [doi](https://doi.org/10.1609/aaai.v24i1.7529); revisión de Mirsky et al. (EUMAS 2022) — [doi](https://doi.org/10.1007/978-3-031-20614-6_16) [curso: A15b].
- Other-play (Hu, Lerer, Peysakhovich, Foerster, ICML 2020): entrenar con el compañero transformado por una simetría del problema elegida al azar impide apoyarse en convenciones arbitrarias; en Hanabi, con personas, 15,75 puntos de media frente a 9,15 del agente de autojuego — [arXiv:2003.02979](https://arxiv.org/abs/2003.02979) [curso: A15b].
- Fictitious Co-Play (Strouse et al., NeurIPS 2021): mejor respuesta a una población de agentes de autojuego y sus puntos de control; con 114 personas en Overcooked, supera a los demás agentes y las personas lo prefieren — [arXiv:2110.08176](https://arxiv.org/abs/2110.08176) [curso: A15b].
- Los agentes de autojuego juegan bien consigo mismos y bastante peor con un modelo de persona (Carroll et al., NeurIPS 2019) — [arXiv:1910.05789](https://arxiv.org/abs/1910.05789); modelado de agentes bajo observabilidad parcial (Papoudakis, Christianos, Albrecht, NeurIPS 2021) — [arXiv:2006.09447](https://arxiv.org/abs/2006.09447) [curso: A15b].

### Inferences
- La heterogeneidad que importa para SAR (dron de ala fija para cubrir área + multirrotor para confirmar; dron + equipo de tierra humano) introduce asimetrías de velocidad, autonomía, sensor y frecuencia de comunicación que un Dec-POMDP homogéneo no recoge. Es terreno poco cubierto por el MARL con drones verificado aquí.
- El *ad hoc teamwork* encaja con un problema práctico real: drones de distintas versiones de software, de otro equipo o de otro fabricante en una misma emergencia. Experimento del curso (`temas/A15b_enjambres-multi-robot`, parte 5): en la búsqueda con tres drones la brecha de juego cruzado entre semillas fue de solo 1,5 puntos, así que Fictitious Co-Play tenía poco que arreglar. La lección: el problema aparece cuando las convenciones aprendidas son arbitrarias, y eso depende de la tarea.

### Gaps
- Equipos ala fija + multirrotor, aire + mar (USV/UAV) y equipos para incendios forestales con resultados reales: sin verificar en esta sesión (cupo agotado). Candidatos sin verificar: proyectos europeos de respuesta a emergencias con drones y trabajos de enjambres para incendios.
- MARL heterogéneo (HetGPPO, Bettini, Shankar, Prorok, AAMAS 2023; control de la diversidad de comportamientos, ICML 2024): sin verificar aquí.

## 6. Teaming humano–enjambre y humano–dron: carga de trabajo, un operador y muchos drones, confianza, explicabilidad, SAR con iniciativa mixta y estudios con equipos de emergencia

### Takeaway
La única evidencia cuantitativa verificada en esta sesión es militar: en OFFSET, una persona supervisó unos 100 robots heterogéneos en misiones urbanas reales, con sobrecarga solo el 3 % del tiempo, y los autores sugieren que el número de robots pesa menos de lo que se pensaba. En SubT, un único supervisor humano por equipo. Los estudios con bomberos o equipos de rescate, la confianza y la explicabilidad de enjambres no se pudieron verificar en esta sesión.

### Cited Findings
- Adams et al. (*IEEE Transactions on Field Robotics*): una persona puede desplegar un enjambre de 100 robots heterogéneos para misiones reales (OFFSET FX-6, Fort Campbell, noviembre de 2021) — [IEEE Xplore](https://ieeexplore.ieee.org/document/10757435/), [arXiv:2308.00102](https://arxiv.org/abs/2308.00102) [búsqueda].
- En un experimento urbano especialmente exigente de varios días, los controladores humanos estuvieron sobrecargados solo el 3 % del tiempo; los autores sugieren que el número de robots puede influir menos en el rendimiento del control humano de lo que se pensaba — [IEEE Spectrum](https://spectrum.ieee.org/darpa-robot) [búsqueda].
- SubT: un único supervisor humano podía interactuar con los robots durante los 60 minutos de la final — [Tranzatto et al., arXiv:2207.04914](https://arxiv.org/abs/2207.04914) [curso: A15b].
- En la autonomía militar actual en Ucrania, según el CSIS, los sistemas «do not perform the entire process of finding, selecting, and engaging targets independently», las decisiones «remain squarely in the human domain» y el operador puede anular la autonomía — [CSIS](https://www.csis.org/analysis/ukraines-future-vision-and-current-capabilities-waging-ai-enabled-autonomous-warfare) [curso: R1b].

### Inferences
- Que en OFFSET la carga no crezca con el número de robots sugiere que lo que la limita es la interfaz y el nivel de abstracción de las órdenes, no el número de robots. Que el operador mandara mediante tácticas de enjambre predefinidas, y no con robots que negocian entre sí bajo incertidumbre, es lo que recuerdo del programa pero no lo verifiqué en esta sesión.
- Para SAR civil, la pregunta abierta relevante para la tesis es cómo comunicar el belief del equipo al humano (mapa de probabilidad de dónde está la víctima, qué se ha descartado y con qué confianza) y cómo incorporar la información del humano (testigos, pistas) como observaciones. Es iniciativa mixta formulada como POMDP; no encontré trabajos verificados que lo hagan con drones.

### Gaps
- Sin verificar (cupo agotado): la revisión de Kolling et al., «Human interaction with robot swarms: a survey» (*IEEE THMS*, 2016); el metaanálisis de Hocraffer y Nam (2017) sobre interfaces para enjambres de UAV; los trabajos de Cleland-Huang, Agrawal et al. sobre explicabilidad y *human-on-the-loop* en DroneResponse; y estudios empíricos con bomberos o equipos de rescate (requisitos, confianza, carga de trabajo). El informe no debe citar ninguno de ellos sin verificarlo antes.
- No tengo cifras verificadas de cuántos drones puede supervisar un operador civil en SAR, ni de la confianza de equipos de emergencia en drones autónomos.

## 7. Revisiones y hojas de ruta 2018–2026 sobre enjambres aéreos y sus problemas abiertos explícitos

### Takeaway
Las revisiones verificadas (Dorigo et al. 2021; Brambilla et al. 2013; Lauri et al. 2023 sobre POMDP en robótica; Tian et al. 2025 sobre UAV y LLM) coinciden en que el salto del laboratorio al mundo real sigue pendiente. La revisión de Chung et al. (T-RO 2018) y la de Coppola et al. (2020) sobre microdrones no se pudieron verificar en esta sesión.

### Cited Findings
- Dorigo, Theraulaz, Trianni (2021), «Swarm robotics: past, present, and future», *Proceedings of the IEEE* 109(7), 1152–1165 — [doi](https://doi.org/10.1109/JPROC.2021.3072740) [curso: A15b].
- La robótica de enjambre busca sistemas más robustos, tolerantes a fallos y flexibles que un robot solo; revisión desde la ingeniería de enjambres: Brambilla, Ferrante, Birattari, Dorigo (2013), *Swarm Intelligence* 7(1), 1–41 — [doi](https://doi.org/10.1007/s11721-012-0075-2) [curso: A15b].
- Escala física máxima de un enjambre de robots (no aéreo): 1000 Kilobots que se autoensamblan en formas 2D comunicándose solo con vecinos a unas tres veces su diámetro (Rubenstein, Cornejo, Nagpal, *Science* 2014) — [doi](https://doi.org/10.1126/science.1254295) [curso: A15b].
- POMDP en robótica, revisión: Lauri, Hsu, Pajarinen (2023), *IEEE T-RO* 39(1), 21–40 — [doi](https://doi.org/10.1109/TRO.2022.3200138) [curso].
- Libro de referencia de MARL: Albrecht, Christianos, Schäfer (2024), *Multi-Agent Reinforcement Learning: Foundations and Modern Approaches*, MIT Press — [marl-book.com](https://www.marl-book.com) [curso: A15a].
- UAV y LLM, revisión: Tian et al. (2025), «UAVs meet LLMs: overviews and perspectives toward agentic low-altitude mobility», *Information Fusion* 122, 103158 — [doi](https://doi.org/10.1016/j.inffus.2025.103158) [curso].
- Llevar los sistemas multi-robot aéreos al mundo real es «un problema de larga data» (MRS Drone) — [arXiv:2306.07229](https://arxiv.org/abs/2306.07229) [búsqueda].

### Inferences
- Los problemas abiertos que se repiten en lo verificado aquí: (1) escalar del laboratorio al exterior sin infraestructura; (2) coordinar con comunicación intermitente y limitada; (3) garantizar la seguridad de comportamientos emergentes; (4) supervisión humana con carga razonable; (5) puentear el sim-to-real de políticas multiagente aprendidas. Los puntos (2) y (5) son los que más encajan con beliefs y world models.

### Gaps
- Sin verificar en esta sesión: Chung, Paranjape, Dames, Shen, Kumar, «A survey on aerial swarm robotics», *IEEE T-RO* (2018); Coppola, McGuire, De Wagter, de Croon, «A survey on swarming with micro air vehicles: fundamental challenges and constraints», *Frontiers in Robotics and AI* (2020) (el buscador devolvió la URL [frontiersin.org/articles/10.3389/frobt.2020.00018](https://www.frontiersin.org/articles/10.3389/frobt.2020.00018) sin título confirmado); Dorigo, Theraulaz, Trianni, «Reflections on the future of swarm robotics», *Science Robotics* (2020); Abdelkader et al., «Aerial swarms: recent applications and challenges» (2021). Sus listas explícitas de problemas abiertos no se pudieron extraer.
- No encontré una hoja de ruta de 2025–2026 específica de enjambres aéreos con IA verificada.

## 8. Qué problemas resisten el progreso de la IA de propósito general (necesitan sistemas descentralizados y conscientes de la física, comunicaciones reales y datos reales) y cuáles podrían resolver los modelos grandes

### Takeaway
Las restricciones que deciden si un enjambre vuela (política a 500 Hz en un microcontrolador, mensajes caros, radio interferida, estela entre drones, colisiones en centímetros) no las quita un modelo más grande; la evidencia verificada dice además que los LLM no planifican de forma fiable sin verificador externo y que se pueden manipular. Lo plausible para los modelos grandes es la capa de misión: interpretar órdenes, resumir para el humano y proponer planes que otro sistema verifica.

### Cited Findings
- Cómputo y frecuencia: la política de enjambre que transfiere tiene unos 10³ parámetros y corre a 500 Hz en el microcontrolador del Crazyflie; varios mensajes por paso son prohibitivos (Batra et al.) — [arXiv:2109.07735](https://arxiv.org/abs/2109.07735) [curso: A15a].
- Física entre agentes: en las carreras multidron de Geles et al. (preprint), modelar la estela entre drones es parte del método y reduce a la mitad las colisiones frente a alternativas de un solo agente — [arXiv:2605.22748](https://arxiv.org/abs/2605.22748) [curso: A15a].
- Comunicaciones reales: la autonomía en Ucrania se busca porque el control manual y las comunicaciones estables son vulnerables a la guerra electrónica (CSIS) — [CSIS](https://www.csis.org/analysis/ukraines-future-vision-and-current-capabilities-waging-ai-enabled-autonomous-warfare) [curso: R1b].
- Del simulador al mundo: el despliegue exterior de un verificador descentralizado de colisiones reveló problemas que la simulación no mostró (preprint) — [arXiv:2611.01081](https://arxiv.org/abs/2611.01081) [búsqueda]; en la persecución multi-UAV, solo la variante con modelo dinámico calibrado y recompensa refinada transfirió — [arXiv:2409.15866](https://arxiv.org/abs/2409.15866) [búsqueda].
- LLM y planificación: los LLM no planifican de forma autónoma pero pueden ayudar dentro de marcos «LLM-Modulo» con verificadores externos (Kambhampati et al., ICML 2024) — [arXiv:2402.01817](https://arxiv.org/abs/2402.01817) [curso: A11].
- Seguridad: RoboPAIR hizo que robots controlados por LLM ejecutaran acciones dañinas (Robey et al., ICRA 2025) — [arXiv:2410.13691](https://arxiv.org/abs/2410.13691) [curso: A11/A14].
- Hay una línea activa de agentes basados en LLM para UAV y «movilidad agéntica a baja altura» (revisión de Tian et al. 2025) — [doi](https://doi.org/10.1016/j.inffus.2025.103158) [curso].

### Inferences
- **Resisten al progreso de los modelos grandes** (buena apuesta para una tesis de 4 años): estimación descentralizada de beliefs con mensajes retrasados, perdidos y limitados; qué comunicar bajo un presupuesto de bits; world models multiagente que funcionen a bordo con cómputo limitado; robustez a compañeros desconocidos o defectuosos; sim-to-real de políticas multiagente con dinámica e interacción aerodinámica; datos y bancos de pruebas con radios y sensores reales. Todos dependen de la física, del canal y de la estructura del problema, no del conocimiento del mundo que aporta un LLM.
- **Pueden absorberlos los modelos grandes** (mala apuesta como contribución central): traducir órdenes en lenguaje natural a misiones, generar informes y explicaciones para el operador, asignación de tareas de alto nivel con pocos agentes y sin plazos estrictos, y probablemente parte de la percepción semántica (reconocer víctimas, humo) en tierra. Ahí la tesis debería usar modelos grandes como componente, no competir con ellos.
- Zona intermedia: la interfaz humano–enjambre (resumir el belief del equipo y recibir pistas del humano). Un LLM puede verbalizar, pero la representación del belief y su actualización son del sistema descentralizado.

### Gaps
- Trabajos concretos de LLM para enjambres (p. ej., SwarmGPT, LLM2Swarm, RoCo, SMART-LLM) y sus resultados en hardware: sin verificar en esta sesión.
- No encontré evidencia verificada de LLM o VLA coordinando enjambres reales al aire libre.

## Nota final: oportunidades de investigación que salen de este mapa (inferencias, para el redactor)
- Belief descentralizado y mensajes bajo un canal real, en búsqueda: un Dec-POMDP de recogida de información (Lauri et al. 2020) resuelto de forma aproximada con un world model latente por dron y mensajes aprendidos, comparando observaciones, beliefs comprimidos y latentes con un modelo de canal realista (retraso, pérdidas, kbit/s). Hueco confirmado por el curso (A15a) y no contradicho aquí.
- Infraestructura en JAX: añadir a Crazyflow/JaxMARL un modelo de radio y de sensores parciales para búsqueda multidron; el modelo UWB/IMU de octubre de 2026 muestra que la comunidad va hacia ahí y que el coste en rendimiento es asumible (~20 %).
- Validación sin volar drones propios: datasets de percepción colaborativa (CoPerception-UAVs) y Crazyflie en laboratorio ajeno, o *hardware-in-the-loop*; el ecosistema Crazyflie concentra casi todos los resultados de MARL real.
- Socialmente útil: SAR con un operador y varios drones, donde el belief del equipo se muestra al humano y las pistas del humano entran como observaciones. OFFSET muestra que un operador puede llevar unos 100 robots en misiones reales; no encontré trabajos que lo hagan mostrando y actualizando beliefs.
