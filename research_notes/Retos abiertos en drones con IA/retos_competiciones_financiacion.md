# Retos, competiciones, financiación y ecosistema para un objetivo ambicioso en drones autónomos con IA (estado a diciembre de 2026)

> **Nota de método (importante para quien redacte el informe).** Fecha de corte: 6-12-2026. En esta sesión la red bloqueó la lectura directa de `xprize.org`, `darpa.mil` y `a2rl.io` (error de DNS del entorno), y el presupuesto de búsquedas web se agotó antes de cubrir los laboratorios internacionales, los programas de la AEI y los programas europeos de incendios. Todo lo que sigue procede de los resultados del buscador, que citan textualmente las páginas enlazadas; **no se pudo abrir cada página para comprobar la cifra en su contexto**. Donde las fuentes discrepan se indica. Antes de publicar una cifra concreta (premios, plazos) conviene abrir la URL oficial. Las cifras que solo publica una empresa se presentan como afirmaciones suyas.
>
> **Verificación posterior (2026-12-06).** Ya se pudieron abrir xprize.org y darpa.mil, y los artículos se cotejaron con arXiv, Crossref y OpenAlex. Cada elemento comprobado lleva **[verificado: fuente]**; el resto, **[sin verificar]**. No eran accesibles a2rl.io, la prensa, las webs de las competiciones universitarias, la Comisión Europea, SESAR, la Xunta, el INTA ni CATEC, así que las secciones 2, 3 y 4 siguen dependiendo de extractos del buscador. Ver el «Registro de verificación» al final.

## 1. Grandes retos con drones y autonomía: estado, resultados y cuáles siguen abiertos en 2027+

### Takeaway
Los grandes retos de 2024–2026 ya han terminado (XPRIZE Rainforest 2024, MBZIRC Maritime 2024, A2RL temporadas 1 y 2, XPRIZE Wildfire en septiembre de 2026, DARPA Lift en agosto de 2026, DARPA Triage en noviembre de 2026). Su lección común es que **la autonomía de extremo a extremo bajo observabilidad parcial sigue sin resolverse**. En XPRIZE Wildfire nadie recibió el premio completo de 3,5 M$ para el primer puesto **[verificado: xprize.org]**; según la prensa, porque ningún equipo apagó del todo el fuego en 10 minutos **[sin verificar en xprize.org]**. En DARPA Lift nadie alcanzó la relación 4:1 en una ronda puntuada **[verificado: darpa.mil]**. Los retos con convocatoria plausible en 2027 o más tarde son las carreras autónomas (Anduril AI Grand Prix, que quiere ser anual y llegar a Europa, y quizá una tercera temporada de A2RL) y una nueva edición de MBZIRC, aún sin fecha.

### Cited Findings

**XPRIZE Wildfire (US$11 M; terminado en septiembre de 2026)**
- Competición global de 11 millones de dólares lanzada en 2023, con 7 M$ en grandes premios, 3 M$ en premios por hitos y 1 M$ de bonus. El *track* de respuesta autónoma (Track B) anunció sus cinco finalistas el 29-1-2026: Anduril, Data Blanket, Dryad, FireSwarm Solutions y Wildfire Quest. Se repartieron a partes iguales 750 000 $. La plataforma de Anduril coordina torres de sensores fijas Sentry con drones Ghost-X. — [XPRIZE, finalistas](https://www.xprize.org/news/meet-the-future-of-autonomous-wildfire-response-xprize-wildfire-announces-finalist-teams-advancing-in-11m-competition); [PR Newswire / XPRIZE](https://www.prnewswire.com/news-releases/meet-the-future-of-autonomous-wildfire-response-xprize-wildfire-announces-finalist-teams-advancing-in-11m-competition-302673499.html) **[verificado: xprize.org]**
- Final del Track B: dos semanas de junio de 2026 cerca de Nenana (Alaska); las pruebas oficiales empezaron el 15 de junio. Había que detectar y suprimir por completo un incendio de alto riesgo en 10 minutos dentro de un área de 1 000 km², sin tocar los fuegos señuelo. Cada equipo vigilaba la zona durante 8 horas, con hasta tres incendios incipientes controlados. Solo compitieron **tres** finalistas: Anduril, AURA Foresight y Dryad. AURA Foresight entró al quedar libre una plaza y une a dos antiguos semifinalistas del Reino Unido y Australia. (Añadido en la verificación.) — [XPRIZE, Finals Testing Recap](https://www.xprize.org/news/finals-testing-autonomous-wildfire-response); [Business Wire (Dryad, 7-7-2026)](https://www.businesswire.com/news/home/20260707802818/en/Dryad-Networks-Reaches-XPRIZE-Wildfire-Finals-Milestone-Demonstrating-Autonomous-Detection-and-Suppression-of-Wildfires-in-Alaska) **[verificado: xprize.org]**
- Los premiados se anunciaron el 23-9-2026 en el New York City Fire Museum. El total de 4,55 M$ es la suma de las cantidades oficiales: 1,05 M$ del Track A, 2,5 M$ del Track B y 1 M$ de bonus. — [XPRIZE, awardees](https://www.xprize.org/news/xprize-wildfire-awardees); [EQS / XPRIZE press release](https://www.eqs-news.com/news/corporate/xprize-wildfire-awards-4-55m-to-innovators-advancing-wildfire-detection-and-response/1a77e438-01a4-474b-9a91-d6819ed8ae06_en); [PG&E](https://www.pge.com/en/newsroom/currents/future-of-energy/xprize-wildfire-awards-4m-to-innovators-advancing-wildfire-detection-and-response.html) **[verificado: xprize.org]** Un medio titula «$11M in awards», lo que choca con los 4,55 M$; probablemente suma toda la bolsa de la competición, que es de 11 M$ según XPRIZE. — [Daily Energy Insider](https://dailyenergyinsider.com/innovation/53889-xprize-wildfire-innovation-competition-doles-out-11m-in-awards/)
- Resultados del Track B (2,5 M$ entre tres finalistas, más el bonus) **[verificado: xprize.org]**:
  - Anduril Industries, 1.º puesto: 1,2 M$, más el bonus Lockheed Martin Accurate Detection & Intelligence de 1 M$ (2,2 M$ en total). — [XPRIZE, awardees](https://www.xprize.org/news/xprize-wildfire-awardees); [Sustainable Skies](https://sustainableskies.org/xprize-wildfire-winners/); [Dealroom](https://app.dealroom.co/news/note/anduril-takes-first-place-in-xprize-wildfire-autonomous-response-track)
  - Dryad Networks, 2.º puesto: 800 000 $, con 170 sensores Silvanet y drones Silvaguard. (Corregido: ya no es solo una afirmación de la empresa; lo confirma XPRIZE.) — [XPRIZE, awardees](https://www.xprize.org/news/xprize-wildfire-awardees); [Business Wire (Dryad, 23-9-2026)](https://www.businesswire.com/news/home/20260923024178/en/Dryad-Wins-International-XPRIZE-Wildfire-Award-for-Autonomous-Wildfire-Detection-and-Suppression)
  - AURA Foresight, 3.er puesto: 500 000 $. XPRIZE dice que cumplió el umbral crítico de detección de 10 minutos. — [XPRIZE, awardees](https://www.xprize.org/news/xprize-wildfire-awardees); [Sustainable Skies](https://sustainableskies.org/xprize-wildfire-winners/)
- **Nadie ganó el gran premio del Track B (3,5 M$).** Las bases ofrecían 3,5 M$ al ganador de cada *track*, y el primer puesto del Track B recibió 1,2 M$ **[verificado: xprize.org]**. La explicación es de la prensa, no de XPRIZE: ningún finalista apagó por completo el fuego de prueba en 10 minutos, y XPRIZE dejó a Anduril repetir la supresión al día siguiente, sin éxito **[sin verificar]**. — [Streamline Feed](https://streamlinefeed.co.ke/news/wildfire-prize-shows-the-hardest-step-is-suppression); [Sustainable Skies](https://sustainableskies.org/xprize-wildfire-winners/)
- Track A (detección desde el espacio): 1,05 M$ repartidos entre cinco equipos. SIRIUS Wildfire Alliance, 1.º, 500 000 $; Team Snuffed, 2.º, 250 000 $; y MyRadar, DeepFire y Mayday.AI, reconocimientos especiales de 100 000 $ cada uno. La final del Track A se celebró en abril de 2026 en Australia, con el New South Wales Rural Fire Service. — [XPRIZE, awardees](https://www.xprize.org/news/xprize-wildfire-awardees); [Timberbiz](https://www.timberbiz.com.au/xprize-global-wildfire-detection-competition-winners/) **[verificado: xprize.org]**
- Bristol: un equipo de robótica de la Universidad de Bristol recibió 500 000 $ en estos premios. Con los datos oficiales, lo más probable es que sea el 3.er puesto de **AURA Foresight en el Track B** (drones), ya que el otro premio de 500 000 $ fue para SIRIUS en el Track A. La Universidad de Sheffield dice que AURA lo forman Sheffield, Bristol y Fire Foresight **[sin verificar: las webs universitarias no eran accesibles]**. — [University of Bristol](https://www.bristol.ac.uk/news/2026/september/bristol-robotics-team.html)

**XPRIZE Rainforest (US$10 M; terminado en noviembre de 2024)**
- Competición de 2019 a 2024. La final se celebró en julio de 2024 en la Amazonía brasileña, y los ganadores se anunciaron el 18-11-2024 en la Cumbre Social del G20, en Río de Janeiro. Limelight Rainforest (antes Team Waponi) ganó el gran premio de 5 M$. Hubo cuatro equipos premiados: Limelight (5 M$), Map of Life Rapid Assessments (2 M$), Brazilian Team (500 000 $) y ETH BiodivX (bonus de 250 000 $). — [XPRIZE](https://www.xprize.org/news/xprize-rainforest-names-limelight-rainforest-winner-of-biodiversity-tech-competition); [Mongabay](https://news.mongabay.com/2024/11/five-year-rainforest-tech-competition-culminates-with-four-winners/) **[verificado: xprize.org]**
- Según XPRIZE, la plataforma de Limelight se coloca con dron en el dosel. Recoge datos bioacústicos, imágenes de insectos y ejemplares atraídos por una trampa de luz, y en la final identificó más de 250 especies y 700 taxones únicos en 24 h. **[verificado: xprize.org]** Los demás usos del dron que citaban los extractos de prensa no aparecen en la nota de XPRIZE **[sin verificar]**: lanzar 10 balsas sobre el dosel, cartografiar con cámaras multiespectrales y lidar, y tomar muestras de agua con bombas y trampas de plancton. — [Unmanned Systems Technology](https://www.unmannedsystemstechnology.com/2024/11/drone-based-rainforest-biodiversity-sampling-tech-wins-xprize-competition/); [ASU News](https://news.asu.edu/20241119-environment-and-sustainability-team-wins-10m-xprize-rainforest-competition-novel-solution)

**DARPA Triage Challenge (terminado el 13-11-2026)**
- La final terminó el 13-11-2026 en Disaster City (College Station, Texas), y DARPA publicó los resultados el 16-11-2026. **[verificado: darpa.mil]** La fecha de inicio (5 de noviembre) sale de la prensa **[sin verificar]**. — [DARPA news](https://www.darpa.mil/news/2026/triage-finals-winners); [Data Phoenix](https://dataphoenix.info/news/darpa-triage-challenge-final-results)
- Premios de la final **[verificado: darpa.mil]**:
  - Systems, categoría *Autonomous platforms* (más vidas salvadas en la prueba de equipos humano-máquina): RoboScout ganó el gran premio de 1,5 M$ y DART quedó segundo con 500 000 $.
  - Systems, categoría *Technical capabilities* (rendimiento global en las pruebas por componentes): 1.º UAS-DTU, 300 000 $, y 2.º Guardian Angel, 150 000 $. Ambos son equipos autofinanciados.
  - Premios por prueba concreta, de 12 500 $ cada uno: DART en localización, triaje rápido y evaluación de traumatismos, y RoboScout en constantes vitales precisas.
  - Data: Disruptors ganó 1 M$ (predicción de intervenciones vitales y asignación de recursos) y OCA-SENTINEL quedó segundo con 300 000 $.
  - Que RoboScout sea de la University of Maryland no figura en darpa.mil **[sin verificar]**. — [DARPA news](https://www.darpa.mil/news/2026/triage-finals-winners); [Data Phoenix](https://dataphoenix.info/news/darpa-triage-challenge-final-results)
- Enfoque de RoboScout **[sin verificar: solo prensa]**:
  - UAV diseñados a medida, con cámara de color, cámara térmica y telémetro láser, que inspeccionan el exterior y construyen un mapa de alta resolución con un pin por víctima y su triaje inicial.
  - Tres Boston Dynamics Spot que cubren interiores y los huecos bajo vehículos.
  - Según un medio, los robots de RoboScout volvían a reevaluar a las víctimas, mientras que DART (sistema solo con drones) evaluaba cada víctima una vez y seguía adelante — [Kantan News](https://kantan.news/news/autonomous-drones-and-robot-dogs-win-darpa-disaster-triage-challenge); [Sureno.ai](https://sureno.ai/news/2026-12-04/robot-dogs-and-drones-win-darpas-disaster-triage-challenge); [MLQ.ai](https://mlq.ai/news/robot-dogs-and-drones-win-15m-darpa-triage-challenge/)
- **Contradicción resuelta: no había tal contradicción.** **[verificado: darpa.mil]** Las dos páginas de DARPA hablan de eventos distintos y de una categoría que no es la de plataformas autónomas:
  - La página Finals da los premios *Technical capabilities* de la **final de 2026**: 1.º UAS-DTU (300 000 $) y 2.º Guardian Angel (150 000 $).
  - La página Results (*resources*) da los premios Systems del **Challenge Event 2 (segundo año, 2025)**: 1.º Coordinated Robotics (300 000 $) y 2.º UAS-DTU (150 000 $). Ese año solo los equipos autofinanciados podían recibir premio.
  - La categoría *Autonomous platforms* de la final la ganaron RoboScout y DART (ver arriba). — [DARPA Finals](https://www.darpa.mil/research/challenges/darpa-triage-challenge/finals); [DARPA Results](https://www.darpa.mil/research/challenges/darpa-triage-challenge/resources)
- UAS-DTU, equipo autofinanciado, cobró 300 000 $ en la final, así que al menos ese equipo era elegible para premio **[verificado: darpa.mil]**. Que venga de la India no figura en darpa.mil **[sin verificar]**. — [DARPA Finals](https://www.darpa.mil/research/challenges/darpa-triage-challenge/finals)

**DARPA SubT (terminado en 2021): lecciones**
- Informe técnico del equipo ganador CERBERUS: Tranzatto et al., «Team CERBERUS Wins the DARPA Subterranean Challenge: Technical Overview and Lessons Learned», *Field Robotics* 4:249–312, 2024, doi [10.55417/fr.2024009](https://doi.org/10.55417/fr.2024009). Revisado por pares. El resumen describe un «sistema de sistemas» de robots con patas y voladores, con percepción multimodal y multirrobot para localizar y mapear con sensores degradados, sin GPS y con comunicaciones denegadas, todo supervisado por un único operador. Hay una versión más breve en *Science Robotics* 7(66), eabp9742, 2022. — [arXiv 2207.04914](https://arxiv.org/abs/2207.04914) **[verificado: arXiv API, OpenAlex]**

**DARPA Lift Challenge (terminado el 9-8-2026)**
- Se celebró en el National Museum of the U.S. Air Force (Dayton, Ohio) y terminó el 9 de agosto de 2026 con la ceremonia de premios. DARPA recibió 489 solicitudes; 225 equipos cumplieron los requisitos técnicos y regulatorios y 132 fueron invitados a competir. **[verificado: darpa.mil]** La fecha de inicio (4 de agosto) y la cifra de «más de 70 equipos» proceden de la prensa y no figuran en darpa.mil **[sin verificar]**. — [DARPA news](https://www.darpa.mil/news/2026/lift-challenge-awards); [DroneXL](https://dronexl.co/2026/08/10/darpa-lift-challenge-results-avidrone/); [UAS Weekly](https://uasweekly.com/2026/08/13/darpa-lift-challenge-sets-aviation-records-and-demonstrates-new-drone-and-uas-capabilities/)
- Ganó AVIDrone, Inc. (Columbia, Maryland) con un helicóptero eléctrico de 29 lb (unos 13,2 kg) que cargó 112 lb (unos 50,8 kg), una relación carga/peso de 3,84:1. Premio: 1,25 M$. **[verificado: darpa.mil, scoreboard]** (Corregido: la versión anterior daba 13,3 kg y 51 kg; DARPA publica las cifras en libras.) El nombre «Katana» y el «rotor único» vienen de la prensa **[sin verificar]**. Segundo, MTech Operations (3,64:1, 750 000 $); tercero, Xtreme Aerial Concepts (3,45:1, 500 000 $). — [DARPA scoreboard](https://www.darpa.mil/research/challenges/lift/dlc-1/scoreboard); [DroneXL](https://dronexl.co/2026/08/10/darpa-lift-challenge-results-avidrone/); [Defense Daily](https://www.defensedaily.com/darpas-lift-challenge-winner-demonstrated-unprecedented-payload-to-weight-ratio/advanced-transformational-technology/)
- El objetivo 4:1 no se alcanzó en ninguna ronda puntuada. DefendTex logró la mayor relación, 9,63:1 (12 lb de aeronave y 112 lb de carga), pero **no completó una ronda puntuada** (*scored run*). Aun así recibió 500 000 $ en la categoría subjetiva *Most Promising Technology*. Los otros premios subjetivos, de 500 000 $ cada uno, fueron para el equipo de micro vehículos aéreos autónomos de la University of Maryland y para Portal Aircraft Company. — [DARPA scoreboard](https://www.darpa.mil/research/challenges/lift/dlc-1/scoreboard) **[verificado: darpa.mil]**
- **Discrepancia sobre el premio resuelta:** según las reglas, quien llegara a 4:1 cobraba el premio completo de su puesto, y quien se quedara por debajo, la mitad. AVIDrone cobró 1,25 M$, que es **la mitad** del premio del primer puesto. Las dos versiones de la prensa eran compatibles. — [DARPA news](https://www.darpa.mil/news/2026/lift-challenge-awards); [DARPA scoreboard](https://www.darpa.mil/research/challenges/lift/dlc-1/scoreboard) **[verificado: darpa.mil]**
- Reto de hardware y propulsión, no de aprendizaje.

**A2RL (Abu Dhabi Autonomous Racing League), carreras de drones**
- Temporada 1 (11–12 de abril de 2025, Abu Dhabi; fecha confirmada en el *preprint* de MonoRace), 14 equipos:
  - Reglas: dron estandarizado con NVIDIA Jetson Orin NX y una única cámara *rolling shutter* (CMOS) frontal más IMU, sin ayudas externas en ninguna fase. La bolsa de premios era de 1 M$. **[verificado: texto completo de arXiv 2601.15222]** El número de equipos (14) y la prohibición explícita de LiDAR, estéreo y GPS no los he comprobado **[sin verificar]**. — [Wikipedia, 2025 A2RL](https://en.wikipedia.org/wiki/2025_Abu_Dhabi_Autonomous_Racing_League); [DroneXL](https://dronexl.co/2025/04/18/ai-powered-drone-beats-human-champions/)
  - Ganó MAVLab (TU Delft) en el Grand Challenge (contrarreloj individual) y venció a tres campeones del mundo humanos en un torneo eliminatorio cara a cara. — [MAVLab](https://mavlab.tudelft.nl/dronerace-defeating-champions/) **[verificado: resumen publicado en Science Robotics (Crossref)]**
- MonoRace, el sistema de MAVLab: Bahnam et al., «MonoRace: Robust monocular AI for champion-level drone racing», *Science Robotics* 11(119), eaee9250, 14-10-2026, doi [10.1126/scirobotics.aee9250](https://doi.org/10.1126/scirobotics.aee9250). Revisado por pares. El título publicado difiere del de [arXiv 2601.15222](https://arxiv.org/abs/2601.15222), «MonoRace: Winning Champion-Level Drone Racing with Robust Monocular AI». **[verificado: Crossref, arXiv API]** Detalles comprobados en el texto completo de arXiv:
  - Cámara *rolling shutter* más IMU, sin captura de movimiento externa.
  - Estimación de pose que combina en una sola optimización PnP las esquinas de varias puertas visibles (dos, en su caso).
  - Calibración de cámara autosupervisada con datos de vuelo.
  - Una red neuronal (G&CNet) que da directamente los comandos de motor, a 500 Hz en el controlador de vuelo.
  - Hasta 100 km/h (28,23 m/s) y un mejor tiempo de 16,56 s en una pista de 11 puertas con apertura interior de 1,5 m.
  - El paper compara con Swift, que usaba odometría visual-inercial estéreo y un modelo de observación entrenado con supervisión de captura de movimiento.
- Temporada 2 (21–22 de enero de 2026, UMEX, Abu Dhabi; una fuente dice 20–22) **[sin verificar: a2rl.io y la prensa no eran accesibles]** — [A2RL](https://a2rl.io/news/45/A2RL-Drone-Championship-Sets-the-Pace-for-AI-in-Autonomous-Flight); [Business Wire](https://www.businesswire.com/news/home/20260126735530/en/A2RL-Drone-Championship-Sets-the-Pace-for-AI-in-Autonomous-Flight); [TII](https://www.tii.ae/insights/watch-human-edges-ai-dramatic-drone-racing-finale-abu-dhabi); [DroneLife](https://dronelife.com/2026/01/28/a2rl-drone-championship-tests-autonomous-racing-performance/)
  - AI Speed Challenge: TII Racing marcó la vuelta más rápida (12,032 s) y MAVLab la segunda (12,832 s).
  - Multi-Drone Gold Race: ganó MAVLab.
  - Multi-Drone Silver Race: ganó FLYBY.
  - Humano contra IA: el campeón mundial de FPV Minchan Kim ganó a TII Racing 5-4 al mejor de nueve; en la carrera decisiva el dron autónomo chocó con una puerta y no se recuperó.
- El grupo español CVAR-UPM compitió en A2RL con su stack Aerostack2. Según la página de un miembro del equipo, quedó 2.º en la Silver multi-drone race de la temporada 2 con un controlador MPCC nuevo; no está confirmado en fuente oficial — [Vimeo, CVAR-UPM](https://vimeo.com/1079143067); [página de un miembro](https://rdasilva01.github.io/) **[sin verificar]**
- **Temporada 3 (2027): no se encontró ninguna convocatoria.** La web de A2RL parecía desactualizada — [a2rl.io](https://a2rl.io/) **[sin verificar]**

**Anduril AI Grand Prix (nuevo en 2026; la final empieza mañana)**
- Lanzado en enero de 2026 con la Drone Champions League: **[sin verificar]**
  - Bolsa de 500 000 $ para los diez primeros, más una entrevista de trabajo en Anduril.
  - Fase de clasificación remota en primavera de 2026: el software de autonomía corre en un entorno virtual.
  - Después, fases presenciales para pasar de simulación a vuelo real.
  - Drones idénticos de Neros Technologies, sin modificaciones de hardware ni pilotos humanos — [Anduril](https://www.anduril.com/news/anduril-launches-the-ai-grand-prix-a-global-autonomous-drone-race); [DroneLife](https://dronelife.com/2026/01/28/anduril-launches-500k-drone-racing-ai-grand-prix/); [DCL](https://dronechampionsleague.com/theaigrandprix2026-announcement/)
- Final: inicialmente prevista para noviembre de 2026 en Columbus (Ohio); informes de octubre la sitúan del **7 al 11 de diciembre de 2026** — [DroneLife, 26-10-2026](https://dronelife.com/2026/10/26/anduril-ai-grand-prix-autonomous-drone-racing/); [sUAS News](https://www.suasnews.com/2026/10/remanguys-from-tallinn-reaches-the-final-of-andurils-ai-grand-prix-a-world-race-of-drones-that-fly-themselves/) **[sin verificar]**
- El finalista estonio Remānguys dice que quedó 9.º de más de 3000 equipos en la clasificación; es una afirmación del propio equipo — [sUAS News](https://www.suasnews.com/2026/10/remanguys-from-tallinn-reaches-the-final-of-andurils-ai-grand-prix-a-world-race-of-drones-that-fly-themselves/) **[sin verificar]**
- La web lista competidores de EE. UU., Japón, Corea del Sur, Países Bajos, Taiwán, Kazajistán, Estonia y China — [theaigrandprix.com](https://www.theaigrandprix.com/) **[sin verificar]**
- Anduril pretende hacerlo anual y extenderlo a Asia, Oriente Medio y Europa (intención de la empresa) — [Built In](https://builtin.com/articles/anduril-ai-grand-prix-2026); [DroneLife](https://dronelife.com/2026/01/28/anduril-launches-500k-drone-racing-ai-grand-prix/) **[sin verificar]**

**MBZIRC**
- La final del Maritime Grand Challenge se celebró en enero–febrero de 2024 en Abu Dhabi: **[sin verificar]**
  - Resultados oficiales: 1.º UNIZG-FER (Croacia), 2.º KAIST y 3.º FLY EAGLE.
  - KAIST declara 650 000 $ de premio.
  - Un medio secundario dice que la organización «no declaró ganadores» sino «equipos con mejor rendimiento» — [MBZIRC results](https://www.mbzirc.com/grand-challenge-final-results); [KAIST](https://news.kaist.ac.kr/newsen/html/news/?mode=V&mng_no=34950)
- La web solo dice «The next MBZIRC is coming soon!», sin fecha — [mbzirc.com](https://www.mbzirc.com/) **[sin verificar]**

**Otros**
- (El supuesto «XPRIZE de 5 M$ con Google para vehículos terrestres todoterreno» se ha movido a «Gaps»: es dudoso; ver allí.)

### Inferences
- **Abiertos o con convocatoria probable en 2027+:**
  - Anduril AI Grand Prix: anual según Anduril, con clasificación solo en simulación, lo que baja mucho la barrera de entrada. Quizá con una edición europea.
  - A2RL temporada 3: sin confirmar.
  - Próximo MBZIRC: anunciado sin fecha.
- **Terminados:** XPRIZE Wildfire, XPRIZE Rainforest, DARPA Triage, DARPA Lift, DARPA SubT, MBZIRC Maritime y A2RL temporadas 1 y 2.
- Las reglas de A2RL (una cámara monocular más IMU, sin ayudas externas) definen un POMDP de estimación de estado con fuertes restricciones de latencia y cómputo. Según la prensa, la final Humano contra IA de 2026 la decidió un error de robustez (el choque con una puerta), no la velocidad media **[sin verificar]**: sería un buen ancla para *belief states* robustos.
- XPRIZE Wildfire y DARPA Triage dejan abiertos huecos concretos y con impacto social. En incendios, al menos un equipo cumplió el umbral de detección de 10 minutos (AURA Foresight, según XPRIZE), pero nadie se llevó el premio completo; la prensa lo atribuye a que la supresión total no se logró. En triaje, revisitar a las víctimas para refinar la creencia parece haber marcado la diferencia frente a evaluarlas una sola vez (lectura de un medio, **sin verificar**). Ambos encajan con planificación activa bajo incertidumbre (POMDP, *information gathering*).
- Una vez publicados, los papers de los ganadores (MonoRace, CERBERUS y, cuando salgan, RoboScout y Dryad) sirven como *baselines* y como lecturas para la tesis.

### Gaps
- En la verificación del 2026-12-06 ya se abrieron xprize.org y darpa.mil (resultados en «Cited Findings»). a2rl.io sigue inaccesible, así que las cifras de A2RL temporada 2, Anduril AI Grand Prix y MBZIRC siguen dependiendo del buscador.
- Resultado de la final del Anduril AI Grand Prix (7–11-12-2026): posterior a la fecha de corte.
- A2RL temporada 3, próximo MBZIRC y nuevos retos DARPA o XPRIZE con drones para 2027–2028: no se encontró nada.
- Referencia dudosa, movida desde «Cited Findings»: un único medio de baja calidad ([news-articles.net](https://science-technology.news-articles.net/content/2026/03/19/google-xprize-launch-5m-autonomous-vehicle-competition.html)) habla de un XPRIZE de 5 M$ con Google para vehículos terrestres todoterreno (marzo de 2026). La lista de competiciones de xprize.org consultada el 2026-12-06 no incluye ningún premio de vehículos autónomos. El único XPRIZE activo de 5 M$ con Google es *XPRIZE Quantum Applications* (Google Quantum AI), así que la noticia probablemente es errónea. Además, no es de drones. **[sin verificar; probablemente erróneo]**
- ~~En qué *track* recibió Bristol los 500 000 $~~. Casi resuelto: con los datos de XPRIZE debe de ser el 3.er puesto de AURA Foresight en el Track B; que Bristol forme parte de AURA no está confirmado en xprize.org. Qué hicieron los equipos del Track A: XPRIZE da una frase por equipo (ver «Cited Findings»).
- Elegibilidad de equipos no estadounidenses en DARPA Triage: UAS-DTU cobró 300 000 $ en la final; que sea un equipo de la India no figura en darpa.mil.
- ~~Contradicción entre las dos páginas de DARPA Triage~~. Resuelto: una página da la final de 2026 (*Technical capabilities*) y la otra el Challenge Event 2 de 2025 (ver «Cited Findings»).

## 2. Competiciones académicas y abiertas a equipos universitarios españoles

### Takeaway
**[sin verificar: ninguna fuente de esta sección era accesible en la verificación del 2026-12-06]** Para un equipo universitario español hay competiciones anuales y accesibles. SUAS (EE. UU.) ya acepta equipos europeos (Polonia en 2026). El IMechE UAS Challenge (Reino Unido) reunió 54 equipos de 16 países en 2026; la inscripción para 2027 cerró el 30-10-2026, así que el objetivo realista es 2028. IMAV (Strasbourg en 2026) combina conferencia y competición, e incluso el Air Cargo Challenge de ala fija de EUROAVIA tiene cabida. No hay ningún reto de carreras de drones en ICRA ni en IROS en 2026. Para autonomía pura basada en aprendizaje, las carreras (A2RL, AI Grand Prix) son el escaparate más visible.

### Cited Findings
- **IMAV 2026:** **[sin verificar]**
  - Del 21 al 25 de septiembre de 2026 en Strasbourg (INSA Strasbourg), con la parte exterior en el campo militar de Haguenau. En 2025 fue en Puebla (México) — [IMAV 2026](https://2026.imavs.org/); [IMAVS.ORG](https://www.imavs.org/imav-2026/); [CFP](https://imav2026.sciencesconf.org/); [repositorio de un equipo](https://github.com/Black-Bee-Drones/imav-2026)
  - Sede y fecha de IMAV 2027: no encontradas.
- **RoboNation SUAS 2026:** **[sin verificar]**
  - Del 14 al 17 de septiembre de 2026 en Skyway Range (Tulsa, Oklahoma).
  - 85 equipos inscritos y 64 clasificados para volar, de 10 países: Australia, Bangladés, Egipto, India, Pakistán, **Polonia**, Arabia Saudí, Tailandia, Türkiye y EE. UU. Otra fuente cuenta 57 equipos presentes.
  - 3.er puesto en *mission demonstration* (2000 $): Warsaw University of Technology (KNR Drone) — [SUAS 2026 results](https://suas-competition.org/2026/results); [RoboNation](https://robonation.org/international-students-put-autonomous-aerial-systems-to-the-test-at-skyway-range/); [Osage News](https://osagenews.org/osage-owned-skyway-range-hosts-international-drone-competition/)
- **IMechE UAS Challenge:** **[sin verificar]**
  - Edición de 2027 del 28 de junio al 1 de julio de 2027 en BMFA Buckminster (Reino Unido); la inscripción cerró el 30-10-2026.
  - Masa máxima al despegue de 10 kg, con fases de diseño, desarrollo y demostración.
  - La edición de 2026 tuvo 54 equipos de 16 países. Los equipos extranjeros deben cumplir la normativa de su propia autoridad aeronáutica — [IMechE UAS Challenge](https://imeche.org/events/challenges/uas-challenge); [IMechE FAQ](https://imeche.org/events/challenges/uas-challenge/team-resources/faqs); [Leonardo UK, 2026](https://uk.leonardo.com/en/news-and-stories-detail/-/detail/2026-imeche-uas-challenge)
  - La Universidad de Bath ganó en 2025 — [IMechE](https://www.imeche.org/news/news-article/university-of-bath-crowned-the-winners-of-uas-challenge-2025)
- **Air Cargo Challenge (EUROAVIA):** **[sin verificar]**
  - Competición europea de ala fija en la que el ganador organiza la siguiente edición: Múnich 2022 y Aquisgrán 2024 (ADDI). Akamodell organiza la edición de Stuttgart.
  - Las plazas de 2024 se agotaron — [EUROAVIA](https://euroavia.eu/projects/air-cargo-challenge/); [Uni Stuttgart](https://www.uni-stuttgart.de/en/university/news/all/Akamodell-Hosts-Air-Cargo-Challenge-in-Stuttgart/); [Aachen 2024](https://www.aachen-drone.de/?p=3126)
  - No es una competición de autonomía.
- **Leonardo Drone Contest:** **[sin verificar]**
  - Creado en 2020 con siete universidades italianas, a las que se sumó Bari en la 4.ª edición.
  - 6.ª edición: 1–2 de octubre de 2025 (Italian Tech Week), con drones y robots terrestres colaborativos en entorno urbano; ganó Roma Tor Vergata — [Leonardo](https://www.leonardo.com/en/innovation-technology/open-innovation/drone-contest); [Il Sole 24 Ore](https://en.ilsole24ore.com/art/university-team-roma-tor-vergata-leonardo-drone-contest-AH2DNsxC)
  - En 2026 lanzó «Drone Contest X» para navegación sin GNSS, abierto a *startups*, *spin-offs* y centros de investigación; las solicitudes cerraron el 31-5-2026 — [Leonardo en X](https://x.com/Leonardo_live/status/2046504583447380180)
- **SAFMC 2026 (Singapur):** **[sin verificar]**
  - 8–9 de abril de 2026; campeón el equipo de NUS ECE (*High-Speed Drone Flock Challenge*). El ITB (Indonesia) ganó el premio a mejor equipo internacional.
  - Organizan DSO National Laboratories y el Science Centre Singapore — [NUS ECE](https://cde.nus.edu.sg/ece/news/nus-ece-team-wins-champion-title-at-safmc-2026-high-speed-drone-flock-challenge/); [ITB](https://itb.ac.id/news/bringing-drone-control-glove-innovation-two-itb-students-win-international-recognition-at-uav-technology-competition-in-singapore/63473); [Science Centre](https://www.science.edu.sg/whats-on/competitions/SAFMC)
  - No hay datos de 2027.
- **ICRA 2026** (Viena, 1–5 de junio de 2026): nueve competiciones, sin ninguna aérea identificada (la BARN Challenge es de robot terrestre) — [ICRA 2026 competitions](https://2026.ieee-icra.org/program/competitions/) **[sin verificar]**
- **IROS:** **[sin verificar]**
  - En IROS 2026 (Pittsburgh) la competición de carreras fue RoboRacer, con coches a escala 1:10, no drones — [RoboRacer @ IROS 2026](https://autodrive-ecosystem.github.io/competitions/roboracer-sim-racing-iros-2026/)
  - Las carreras autónomas de drones de IROS se celebraron de 2016 a 2019 — [historia en GitHub (fuente débil)](https://github.com/branes-ai/racing-drone/pull/51)
- **ELROB 2026:** **[sin verificar]**
  - Del 15 al 19 de junio de 2026 en el campo militar de Thun (Suiza), organizado por armasuisse S+T con Fraunhofer FKIE y RUAG.
  - Es un *trial*, no una competición: 21 equipos y escenarios Convoy, Reconnaissance, Mule y Search & Rescue.
  - Los jueces no hallaron ningún sistema que cumpliera todos los requisitos — [Fraunhofer FKIE review](https://www.fkie.fraunhofer.de/en/press-releases/elrob-2026-review.html); [armasuisse](https://www.ar.admin.ch/en/news-elrob-en); [Shephard](https://www.shephardmedia.com/news/landwarfareintl/uncrewed-ground-vehicles-put-to-the-test-as-nato-eyes-autonomous-shift/)
  - Orientación militar; una fuente destaca la cooperación UGV/UAS en 2026 — [EFD](https://www.efd.admin.ch/en/newnsb/noLYvwsY_h77Dzp4A_aF_)
- **EnRicH:** en la 5.ª edición (2025, central nuclear de Zwentendorf, cerca de Viena) se probaron robots terrestres y drones; no hay datos de 2026 — [armasuisse](https://www.ar.admin.ch/en/news-elrob-en) **[sin verificar]**
- **European Robotics Forum 2027:** **[sin verificar]**
  - En Birmingham (ICC), del 2 al 4 de marzo de 2027 (una fuente dice del 1 al 5).
  - Organizan el MTC y la University of Birmingham con euRobotics. Es un foro con *workshops*, no una competición — [euRobotics](https://eu-robotics.net/news-release-european-robotics-forum-heads-to-birmingham-in-2027/); [IFR](https://ifr.org/event/european-robotics-forum-2027); [MTC](https://www.the-mtc.org/news-and-events/european-robotics-forum-2027-be-co-hosted-mtc-birmingham)
  - El GRVC ha organizado *workshops* de robótica aérea en el ERF — [GRVC](https://grvc.us.es/erf-aerial-robotics-workshop/agenda/)
- La comunidad ROS mantiene una lista viva de eventos de robótica aérea — [Aerial Robotics Landscape, Events](https://ros-aerial.github.io/aerial_robotic_landscape/events/) **[sin verificar]**

### Inferences
- Para el equipo de ala fija de un estudiante, **SUAS e IMechE** son las que más se parecen a una misión real (autonomía, carga, ala fija permitida) y aceptan equipos europeos. La edición accesible del IMechE es la de 2028, porque la de 2027 ya cerró. IMAV mezcla paper y competición, útil para un doctorando.
- Para el aprendizaje sobre *belief states*, la vía más directa son las carreras autónomas (AI Grand Prix con clasificación en simulación; A2RL si convoca) y los retos sin GNSS (Leonardo Drone Contest X), donde la estimación bajo observabilidad parcial lo es todo.
- En 2026 no se encontró ninguna competición aérea en ICRA ni en IROS; los foros académicos europeos (ERF 2027) sirven para *networking*, no para competir.

### Gaps
- Fechas y sedes de IMAV 2027, SUAS 2027, SAFMC 2027, ELROB/EnRicH 2027, la próxima Air Cargo Challenge y nuevas ediciones de la competición de Leonardo: no encontradas.
- Requisitos exactos de autonomía en los reglamentos de 2027 de SUAS e IMechE (no se pudieron leer).
- Si hubo equipos españoles en SUAS 2026, IMechE 2026 o IMAV 2026 (en la lista de países de SUAS 2026 no figura España).
- Competiciones de IA de la Drone Racing League, retos de campo de euROBIN y retos de IROS/ICRA 2027: sin datos (presupuesto de búsqueda agotado).

## 3. Financiación europea: Horizon Europe, ERC, MSCA, SESAR y redes

### Takeaway
**[sin verificar: ninguna fuente de esta sección era accesible en la verificación del 2026-12-06]** Para un doctorando de primer año, la financiación europea es sobre todo una **vía a medio plazo**:
- **Durante la tesis**, participar a través del grupo en consorcios de Horizon Europe Cluster 3. La convocatoria de 2027 abre el 5-5-2027 y cierra el 4-11-2027.
- **Tras la tesis**, la MSCA Postdoctoral Fellowship. La de 2026 cerró el 9-9-2026 con 399,05 M€.
- **Más adelante**, el ERC Starting Grant: hasta 1,5 M€ en 5 años, y desde la convocatoria de 2027 se admiten candidatos hasta 10 años después de la tesis.

SESAR 3 prepara su última convocatoria de investigación exploratoria (ER4), cuyas especificaciones debían adoptarse en diciembre de 2026.

### Cited Findings
- **Horizon Europe Cluster 3 (Civil Security for Society):** **[sin verificar]**
  - Convocatorias de 2026: del 6-5-2026 al 5-11-2026 (ya cerradas).
  - Convocatorias de 2027: del 5-5-2027 al 4-11-2027, en una sola fase — [Innovate UK Business Connect](https://iuk-business-connect.org.uk/opportunities/horizon-europe-2026-27-civil-security-for-society-cluster-3/); [Accelopment](https://accelopment.com/blog/funding/horizon-europe-cluster-3-security-2026/)
  - Hay un *destination* «Disaster-Resilient Society» con el tema HORIZON-CL3-2027-01-DRS-04, «Enhancing preparedness for large-scale cross-border disasters» — [Innovate UK Business Connect](https://iuk-business-connect.org.uk/opportunities/horizon-europe-2026-27-civil-security-for-society-cluster-3/); presentación de la DG HOME: [APRE](https://apre.it/wp-content/uploads/2025/12/Giacinti_HE-Cluster-3-work-programme-2026_DG_HOME.pdf)
  - Un tema sobre enjambres UAS en seguridad física aparece solo en un listado de terceros: **no verificado** — [MIC](https://microfluidics-innovation-center.com/calls-for-proposals/horizon-europe-2026-2027-ordered-by-microfluidic-relevance/horizon-europe-cluster-3-2026-2027/)
  - Fuente oficial: [EC, work programmes](https://research-and-innovation.ec.europa.eu/funding/funding-opportunities/funding-programmes-and-open-calls/horizon-europe/horizon-europe-work-programmes_en)
- **MSCA Postdoctoral Fellowships 2026 (HORIZON-MSCA-2026-PF-01):** **[sin verificar]**
  - Del 9-4-2026 al 9-9-2026, con 399,05 M€: 339,19 M€ para European Fellowships y 59,86 M€ para Global Fellowships.
  - Resultados previstos hacia febrero de 2027 — [EURAXESS](https://euraxess.ec.europa.eu/worldwide/south-korea/news/msca-opens-eu399-million-call-postdoctoral-fellowships); [EURAXESS LAC](https://euraxess.ec.europa.eu/worldwide/lac/news/2026-msca-postdoctoral-fellowships-call-open-what-it-means-lac-researchers-and)
  - Un agregador sitúa el plazo de 2027 el 8-9-2027 (**no verificado**).
- **MSCA Doctoral Networks 2026:** **[sin verificar]**
  - Plazo: 24-11-2026, 17:00 (Bruselas), ya cerrado.
  - Presupuesto indicativo de 593,03 M€ según la página de la convocatoria; otras fuentes dan 628,03 M€ o 645,99 M€ tras ampliaciones — [Horizon Europe Moldova (call page)](https://horizoneurope.md/en/opportunities/item/horizon-msca-2026-dn-01-01/); [Accelopment](https://accelopment.com/blog/funding/msca-doctoral-networks-2026-key-changes/); [Innovayt](https://innovayt.eu/news/msca-doctoral-networks-2026-timeline-budget-and-how-to-prepare-a-competitive-proposal/)
  - Financia redes que contratan doctorandos; un doctorando ya contratado no es solicitante.
- **ERC Starting Grant 2027:** **[sin verificar]**
  - Plazo: 14-10-2026 (cerrado).
  - Hasta 1,5 M€ en 5 años.
  - Elegibilidad: tesis defendida como máximo 10 años antes del 1-1-2027, frente a la ventana anterior de 2–7 años.
  - Nuevas restricciones de reenvío según la nota de Step 1 en 2025 y 2026 — [ERC](https://erc.europa.eu/news-events/news/applying-erc-grant-2027-competitions-what-you-need-know); [Science|Business](https://sciencebusiness.net/news/european-research-council/erc-announces-stricter-application-rules-2027-calls); [ERC, changes](https://erc.europa.eu/news-events/news/changes-2026-and-2027-work-programmes); [Boğaziçi](https://projectoffice.bogazici.edu.tr/en/announcements/erc-starting-grant-2027-call-deadline-14-octo/5803)
- **SESAR 3 JU:** **[sin verificar]**
  - El programa de trabajo bianual 2026–2027 prevé lanzar la última convocatoria de investigación exploratoria, ER4: investigación fundamental (TRL 0–1) y aplicada (TRL 1–2) del ATM Master Plan.
  - Sus especificaciones técnicas debían adoptarse en el Governing Board en diciembre de 2026 — [SESAR JU, WP 2026–2027 (PDF)](https://www.sesarju.eu/sites/default/files/documents/reports/Bi-Annual%20Work%20Programme%20for%20years%202026-2027%20Adopted.pdf)
  - Una convocatoria de 2025 dio 42 proyectos Digital European Sky; las cifras de inversión discrepan entre unos 350 M€ y 410 M€. Incluyen reglas de vuelo digitales para drones y eVTOL y operaciones U-space más complejas — [Unmanned Airspace](https://www.unmannedairspace.info/uncategorized/digital-flight-rules-and-complex-u-space-operations-receive-new-sesar-ju-funding/); [SESAR JU](https://www.sesarju.eu/news/europes-skies-get-digital-upgrade-thanks-eur-410-million-innovation-investment)
  - En junio de 2026 arrancaron 49 proyectos nuevos, uno de ellos sobre la integración de UAS y aviación tripulada en U-space — [SESAR JU](https://www.sesarju.eu/)
- **euROBIN:** el GRVC (Sevilla) es socio de la red — [euROBIN success stories](https://www.eurobin-project.eu/index.php/showroom/success-stories); [GRVC](https://grvc.us.es/) **[sin verificar]**

### Inferences
- Calendario realista para el doctorando:
  - 2027–2029: entrar en propuestas de Cluster 3 (desastres e incendios) o SESAR ER4 a través del grupo o de socios como CATEC, GRVC o empresas del Polo de Rozas.
  - Tras defender, hacia 2029–2030: MSCA PF, con plazo cada septiembre si se mantiene el patrón.
  - Años después: ERC StG. Con la ventana de 10 años no hay prisa, pero las reglas pueden cambiar.
- Un tema como «*belief states* para drones en incendios forestales o SAR marítimo» encaja con el *destination* Disaster-Resilient Society de Cluster 3 y con la agenda de U-space de SESAR (operaciones BVLOS seguras).

### Gaps
- Temas concretos de Cluster 4 (Digital, Industry and Space: robótica e IA) y Cluster 5 relacionados con drones en el programa de trabajo 2026–2027: no verificados; solo se localizó el PDF del borrador de CL4 — [borrador CL4](https://innovationisrael.org.il/iserd/wp-content/uploads/sites/5/2025/08/CL4-2026-2027_07_10_2025_v3.pdf)
- Programas europeos específicos de incendios (proyectos Horizon de *wildfire*, rescEU, plan de acción de prevención de incendios de la UE): no investigados por falta de presupuesto de búsqueda.
- Elegibilidad detallada de MSCA PF (años desde la tesis, regla de movilidad): no verificada en esta sesión.
- Estado de euROBIN en 2026–2027 y otras redes (ADRA, euRobotics topic groups): no verificado.
- Fecha de apertura y temas de SESAR ER4: no encontrados.

## 4. Ecosistema en España y Galicia: instituciones, programas y ensayos

### Takeaway
**[sin verificar: salvo Aerostack2, ninguna fuente de esta sección era accesible en la verificación del 2026-12-06]** Galicia tiene un ecosistema de drones real, aunque **en reorientación hacia defensa y seguridad**:
- **Civil UAVs Initiative (Xunta):** desde 2015/2016, con socios estratégicos hasta 2026.
- **Polo Aeroespacial de Rozas (Lugo):** con el centro de ensayos INTA–Xunta CIAR.
- **Iniciativa Estratégica en Seguridad, Defensa y Aeroespacio 2025–2030:** 183 M€ de la Xunta, unos 900 M€ movilizados.
- **Consorcio Aeroespacial Gallego**, con su congreso en Ourense.
- **Una Cátedra Indra de Sistemas Aéreos Autónomos** en el campus de Ourense de la UVigo.

En incendios, la Xunta amplió la red de drones del Pladiga 2026 (213 M€) y probó drones militares y *drone-in-a-box*. En el mar, hay vigilancia pesquera con drones de una empresa de Nigrán. Fuera de Galicia, los referentes son CATEC/ATLAS (Jaén), GRVC (Sevilla) y CVAR-UPM (Madrid).

### Cited Findings

**CIAR (Rozas, Lugo)**
- Es un centro de ensayos del INTA en el aeródromo de Rozas (LERO, Castro de Rei, a 8 km de Lugo), iniciativa conjunta del INTA y la Xunta a través de GAIN e IGAPE. **[sin verificar]**
- Está pensado para aeronaves tripuladas y no tripuladas, financiado con FEDER 2014–2020 — [Wikipedia](https://en.wikipedia.org/wiki/Rozas_Airborne_Research_Center); [INTA CIAR](https://www.inta.es/CIAR/en/); [INTA ICTS-PAI](https://www.inta.es/ICTS-PAI/en/instalaciones/segmento-terreno/ciar/); [INTA, Libro CIAR](https://www.inta.es/export/sites/default/.galleries/CIAR-Descarga/Libro-CIAR.pdf) **[sin verificar]**
- **Nombre:** los documentos del INTA usan «Centro de Investigación Aeroportada de Rozas – Lugo (CIAR)» y la búsqueda devuelve también «Aerotransportada»; en inglés, «Rozas Airborne Research Center». Conviene citar la forma del INTA, «Aeroportada». **[sin verificar]**
- Allí se hacen ensayos de drones según el Reglamento Delegado (UE) 2019/945, clases C0–C6 — [Alter Technology](https://www.altertechnology-group.com/en/flight-tests-at-the-rozas-airbone-research-centre/) **[sin verificar]**
- Indra opera allí el Targus — [Wikipedia](https://en.wikipedia.org/wiki/Rozas_Airborne_Research_Center) **[sin verificar]**
- No se encontraron noticias de 2026 sobre el CIAR.

**Civil UAVs Initiative**
- Estrategia de la Xunta para aeronaves no tripuladas civiles, creada en 2015/2016 (las fuentes difieren). **[sin verificar]**
- Su Estrategia 2021–2025 tenía siete programas y 30 acciones para desarrollar Rozas como centro de I+D+i — [Civil UAVs Initiative](https://www.civiluavsinitiative.com/estrategia-2021-2025-es/programa-de-id/); [Ministerio de Defensa](https://www.tecnologiaeinnovacion.defensa.gob.es/es-es/Contenido/Paginas/detalleiniciativa.aspx?iniciativaID=410) **[sin verificar]**
- Socios estratégicos hasta 2026: Airbus, Avincis (antes Babcock) y Telespazio — [Infoespacial](https://www.infoespacial.com/texto-diario/mostrar/4236366/civil-uavs-initiative); [Telespazio](https://www.telespazio.es/en/news-and-stories-detail/-/detail/telespazio-civil-uavs-iniciative) **[sin verificar]**
- La inversión movilizada discrepa entre fuentes: 296 M€ frente a 164 M€ — [Infodron](https://www.infodron.es/texto-diario/mostrar/4068304/xunta-galicia-elige-airbus-como-nuevo-socio-civil-uavs-initiative); [Fundación Chile-España](https://www.fundacionchile-espana.org/galicia-apuesta-por-la-innovacion-en-drones-con-la-civil-uavs-initiative) **[sin verificar]**

**Iniciativa Estratégica en Seguridad, Defensa y Aeroespacio de Galicia 2025–2030**
- Movilizará unos 900 M€ con una aportación de la Xunta de 183 M€, en tres programas y 21 actuaciones — [Xunta, nota de prensa](https://www.xunta.gal/es/notas-de-prensa/-/nova/012624/rueda-anuncia-que-primera-estrategia-gallega-aeroespacioo-seguridad-defensa-movilizara); [documento en inglés](https://ficheiros-web.xunta.gal/cei/aeroespazo-seguridade-defensa/IE-aeroespazo-seguridade-defensa-ing.pdf) **[sin verificar]**
- Identifica unas 140 entidades, entre ellas universidades y centros tecnológicos. **[sin verificar]**
- Abrió una convocatoria de 40 M€ para empresas y centros tecnológicos, con prioridad para lo que se fabrique en Galicia — [Diario de Santiago](https://www.diariodesantiago.es/galicia/galicia-entra-en-la-nueva-carrera-tecnologica-de-la-defensa-y-el-aeroespacio/) **[sin verificar]**
- El polo de Rozas se reorienta de drones civiles a defensa y seguridad — [El Progreso](https://www.elprogreso.es/articulo/a-chaira/xunta-reorienta-polo-rozas-defensa-seguridad/202506291832151891713.html) **[sin verificar]**
- El Comité Europeo de las Regiones la destacó en octubre de 2026 — [Galiciapress](https://www.galiciapress.es/articulo/economia/2026-10-12/6048773-informe-comite-regiones-destaca-iniciativa-estrategica-seguridad-aeroespacio-xunta) **[sin verificar]**

**Industria y universidad en Galicia**
- **Consorcio Aeroespacial Gallego (CAG):** más de 40 organizaciones (empresas, universidades y centros tecnológicos). Organiza el CIAG, congreso internacional aeroespacial que se celebra en Ourense; entre sus miembros está el fabricante de drones SAEGA — [CAG members](https://www.consorcioaeroespacial.com/en/members/); [CAG, CIAG en Ourense](https://www.consorcioaeroespacial.com/la-vi-edicion-del-congreso-internacional-aeroespacial-ciag-reune-en-ourense-a-los-lideres-de-esta-industria/) **[sin verificar]**
- **UVigo:** **[sin verificar]**
  - Cátedra Indra de Sistemas Aéreos Autónomos en el campus de Ourense (formación, transferencia e I+D+i en RPAS); fecha de creación no verificada — [El Diario Pyme](https://eldiariopyme.es/en/galicia/general/uvigo-and-indra-establish-chair-in-autonomous-aerial-systems-in-ourense)
  - Grupo AEROLAB (Ourense, creado en 2023), con miembros de Física, Ingeniería Aeroespacial e Informática — [AEROLAB](https://aerolab5.wixsite.com/aerolab)
  - Primera universidad española autorizada para trabajos aéreos con drones, a través del CACTI — [UVigo](https://www.uvigo.gal/es/node/94390)
  - Proyecto RadioUAV de atlanTTic (2019–2021) — [atlanTTic](https://atlanttic.uvigo.es/en/investigacion/proxecto-investigacion/radiouav-drones-para-aplicacions-mais-ala-do-visible/)

**Incendios en Galicia**
- El Pladiga 2026 cuenta con una inversión récord de 213 M€ y una red de drones ampliada — [Galicia Universal](https://galiciauniversal.org/la-xunta-aprueba-el-pladiga-2026-mas-brigadas-drones-y-una-udex-reforzada-contra-los-incendios/) **[sin verificar]**
- **Operación Centinela Gallego 2026:** del 10 de agosto al 25 de septiembre, con 35 patrullas militares y, por primera vez, drones en 39 municipios — [La Región](https://www.laregion.es/galicia/galicia-refuerza-vigilancia-incendios-forestales-militares-drones_1_20260810-4380634.html); [Moncloa.com](https://www.moncloa.com/2026/08/11/patrullas-militares-incendios-galicia-3413778/) **[sin verificar]**
- Abanca y Afundación ceden a la Xunta tres sistemas DroneSafeBox durante 2026. Son de la gallega ITG DroneSolutions y hacen vuelos automáticos de vigilancia sin operador presente — [La Región](https://www.laregion.es/galicia/drones-refuerzan-lucha-incendios-galicia_1_20251202-4079242.html); [Xunta](https://www.xunta.gal/es/notas-de-prensa/-/nova/019381/medio-rural-destaca-colaboracion-publico-privada-lucha-contra-los-incendios-presentacion) **[sin verificar]**
- La UIFO usó drones para investigar el incendio de Calvos de Randín (Ourense) en septiembre de 2026 — [Galiciapress](https://www.galiciapress.es/articulo/ultima-hora/2026-09-25/6028796-xunta-emplea-drones-esclarecer-causas-incendio-calvos-randin-hacer-tareas-vigilancia) **[sin verificar]**

**Mar en Galicia**
- Desde mayo de 2017 Sasemar usó un RPAS de la EMSA, dirigido desde el centro de salvamento de Finisterre, para vigilar tráfico, contaminación y pesca. La noticia es antigua y no se encontró el estado actual — [Puente de Mando](https://www.puentedemando.com/sasemar-emplea-un-dron-para-vigilar-las-costas-de-galicia/) **[sin verificar]**
- En noviembre de 2026 el Ministerio adjudicó a Marine Instruments (Nigrán) la vigilancia pesquera con drones M5D-Airfox desde tres patrulleros de la Armada, por 5,5 M€. La empresa cita otros usos como el salvamento o el control de fronteras — [Moncloa.com](https://www.moncloa.com/2026/11/26/vigilancia-pesquera-drones-marine-instruments-3475020/); [Autonoción](https://www.autonocion.com/dron-solar-airfox-patrulleros-armada/) **[sin verificar]**

**CATEC (Andalucía)**
- Opera los centros de ensayo ATLAS en Jaén y tiene el certificado LUC de AESA. Según CATEC, es el único operador en España con LUC y aeródromos propios — [CATEC](https://info.catec.aero/en/news/catec-has-been-awarded-the-light-uas-operator-certificate-luc-by-aesa-in-spain-strengthening-its-capacity-to-carry-out-advanced-drone-testing-and-flights/) **[sin verificar]**
- Lidera el proyecto ARESIA de navegación sin GNSS, con validación a TRL 6 en ATLAS Alpha (Villacarrillo) sobre la plataforma SCRAB II de Sener y con Multiverse Computing como socio — [CATEC ARESIA](https://info.catec.aero/en/innovation-technology/catec-is-leading-the-aresia-project-which-will-develop-a-new-generation-of-autonomous-air-navigation-without-a-gnss-signal/) **[sin verificar]**
- Participó en U-ELCOME (Eurocontrol), con transporte médico con drones en Sevilla — [ATLAS](https://www.atlascenter.aero/en/news/successful-completion-of-the-u-elcome-drone-project-tests-in-which-catec-participates/) **[sin verificar]**
- La Junta de Andalucía destina 5 M€ en 2026 al centro de innovación de drones de Sevilla (CUAM) — [Aerópolis](https://www.aeropolis.es/boletin/en/the-andalusian-regional-government-will-pay-the-full-e5-million-allocated-for-2026-for-the-seville-drone-innovation-center-in-a-single-payment/) **[sin verificar]**

**Grupos de investigación en España**
- **GRVC (Universidad de Sevilla):** **[sin verificar]**
  - Coordina AERIAL-CORE (Aníbal Ollero) y participó en AEROARMS, ambos sobre manipulación aérea e inspección.
  - Es socio de euROBIN y tiene el proyecto nacional ROBMIND (manipulación aérea a TRL 6/7) — [GRVC](https://grvc.us.es/); [GRVC national projects](https://grvc.us.es/national-projects/); [Sevilla TechPark](https://sevillatechpark.es/en/drones-inteligentes-desarrollados-en-sevilla-techpark-llegan-al-parlamento-europeo/)
  - No se encontró ningún proyecto de aprendizaje del GRVC en 2026.
- **CVAR-UPM:**
  - Desarrolla Aerostack2, un *framework* ROS 2 de código abierto para uno o varios drones: Fernández-Cortizas, Molina, Arias-Pérez, Pérez-Seguí, Pérez-Saura y Campoy, «Aerostack2: A Software Framework for Developing Multi-robot Aerial Systems», arXiv 2303.18237 (2023, revisado en 2024). Es un *preprint* enviado a IEEE RA-L; no encontré versión publicada. — [arXiv 2303.18237](https://arxiv.org/abs/2303.18237) **[verificado: arXiv API, OpenAlex]**
  - Compite en A2RL (ver la sección 1). Su control de carreras en 2026 es MPCC, basado en modelos; no se confirmó trabajo de RL en carreras. **[sin verificar]**

### Inferences
- Para el doctorando, el «ecosistema» más cercano tiene varias piezas:
  - La Cátedra Indra en su propio campus.
  - El CAG y el CIAG en Ourense, como escaparate y punto de contacto con empresas.
  - El CIAR/Rozas para ensayos de vuelo si algún día hiciera falta (el curso no vuela drones).
  - La Xunta (Medio Rural) como usuario final en incendios.
  - Empresas gallegas de drones: ITG DroneSolutions, Marine Instruments, SAEGA.
- La reorientación de Rozas hacia defensa y seguridad puede abrir financiación, pero también condicionar los temas. Un objetivo de «uso civil y social», como incendios o salvamento marítimo, puede seguir encajando en el componente de seguridad.
- El hueco técnico que dejó XPRIZE Wildfire en la supresión, junto con la apuesta de la Xunta por drones de vigilancia, sugiere un objetivo con impacto local: detección y seguimiento de incendios con varios drones bajo humo y oclusión, formulado como POMDP o *belief*-MARL.
- CATEC (ARESIA, sin GNSS) y CVAR-UPM (A2RL, Aerostack2) son los socios españoles más naturales para estancias cortas o colaboraciones en navegación bajo observabilidad parcial.

### Gaps
- **Programas de la Agencia Estatal de Investigación** (FPI y ayudas de movilidad para estancias breves, Proyectos de Generación de Conocimiento) y **ayudas de la Xunta/GAIN** (predoctorales, Programa Talento): no investigados por falta de presupuesto de búsqueda.
- Estado de la Civil UAVs Initiative después de 2026 y su balance final; actividad del CIAR en 2026.
- Ensayos actuales de drones de Salvamento Marítimo en Galicia (solo hay datos de 2017).
- Otros grupos españoles de robótica aérea con aprendizaje (por ejemplo CAR CSIC-UPM, IRI, Universidad de Zaragoza, ETSIAE-UPM): no verificados.
- Fecha de creación y actividad de la Cátedra Indra en Ourense: no verificadas.

## 5. Laboratorios internacionales de referencia en robótica aérea con aprendizaje (2025–2026)

### Takeaway
En esta sesión solo se pudo verificar la actividad reciente de **MAVLab (TU Delft)**: MonoRace, ganador de A2RL 2025 con una cámara monocular más IMU y redes que dan directamente los comandos de motor, publicado en *Science Robotics* **[verificado: Crossref, arXiv]**; además ganó el oro multi-drone en A2RL 2026 **[sin verificar]**. También aparecen en los resultados **TII Racing** (Abu Dhabi), la vuelta autónoma más rápida de A2RL 2026 **[sin verificar]**, y RoboScout, ganador de DARPA Triage **[verificado: darpa.mil]**, que la prensa sitúa en la **University of Maryland** **[sin verificar]**. El resto de laboratorios pedidos (UZH RPG, ETH ASL, MIT, UPenn GRASP, Caltech, HKU MaRS, ZJU FAST Lab, KTH) **no se pudo verificar**: se agotó el presupuesto de búsqueda.

### Cited Findings
- **MAVLab, TU Delft:**
  - MonoRace ganó A2RL 2025 contra todos los equipos de IA y tres campeones humanos. **[verificado: Crossref (resumen en Science Robotics 11(119), eaee9250, 2026)]**
  - Usa una cámara *rolling shutter* más IMU, una G&CNet que da los comandos de motor y calibración autosupervisada — [arXiv 2601.15222](https://arxiv.org/abs/2601.15222); [Science Robotics](https://doi.org/10.1126/scirobotics.aee9250); [MAVLab](https://mavlab.tudelft.nl/dronerace-defeating-champions/) **[verificado: Crossref, texto completo de arXiv]**
  - En A2RL 2026 ganó la Multi-Drone Gold Race y fue segundo en el AI Speed Challenge (12,832 s) — [A2RL / Business Wire](https://www.businesswire.com/news/home/20260126735530/en/A2RL-Drone-Championship-Sets-the-Pace-for-AI-in-Autonomous-Flight) **[sin verificar]**
- **TII Racing (Technology Innovation Institute, Abu Dhabi):** vuelta autónoma más rápida de A2RL 2026 (12,032 s); perdió 4-5 contra el campeón humano en la final — [TII](https://www.tii.ae/insights/watch-human-edges-ai-dramatic-drone-racing-finale-abu-dhabi) **[sin verificar]**
- **University of Maryland (RoboScout):** RoboScout ganó el gran premio Systems de DARPA Triage (1,5 M$) **[verificado: darpa.mil]**. Su pertenencia a la University of Maryland y el uso de UAV a medida y Spot vienen de la prensa **[sin verificar]**. — [DARPA](https://www.darpa.mil/news/2026/triage-finals-winners); [Kantan News](https://kantan.news/news/autonomous-drones-and-robot-dogs-win-darpa-disaster-triage-challenge)
- **UZH RPG:** su trabajo de 2025–2026 no se verificó **[sin verificar]**. MonoRace se compara con Swift (Kaufmann et al., *Nature* 620:982–987, 2023, doi 10.1038/s41586-023-06419-4, según la referencia 20 del artículo), que usaba odometría visual-inercial estéreo y un modelo de observación entrenado con supervisión de captura de movimiento — [arXiv 2601.15222](https://arxiv.org/abs/2601.15222) **[verificado: texto completo de arXiv]**
- En ICRA 2026 hubo una *keynote* sobre vuelo ágil de cuadricópteros basado en visión; el resultado no identifica al ponente — [ICRA 2026 program](https://2026.ieee-icra.org/program/) **[sin verificar]**

### Inferences
- MAVLab es el candidato más alineado y verificado para una estancia. Está en Europa, compite y gana en carreras monocular más IMU (observabilidad parcial, cómputo embarcado limitado) y publica sus métodos. Un doctorando español puede plantear una estancia con ayudas de movilidad (pendiente de verificar).

### Gaps
- Trabajo de 2025–2026 de UZH RPG, ETH ASL, MIT (ACL, SPARK…), UPenn GRASP, Caltech (CAST/ARCL), HKU MaRS, ZJU FAST Lab y KTH: **no verificado** (presupuesto de búsqueda agotado). Hay que completarlo con búsquedas en sus webs y en papers recientes antes de recomendarlos con datos concretos.
- Programas de estancias (mención internacional, ayudas EST de la AEI, Erasmus+ prácticas de doctorado) y su compatibilidad con cada laboratorio: no investigados.

## Registro de verificación (2026-12-06)

**Cómo se comprobó.**
- XPRIZE: en xprize.org se leyeron la página de Wildfire (bases y reparto de los 11 M$), el anuncio de los finalistas del Track B (29-01-2026), el resumen de las finales en Nenana (junio de 2026), la página de premiados (23-09-2026) y la nota del ganador de Rainforest (18-11-2024).
- DARPA: en darpa.mil se leyeron la noticia de resultados de Triage (16-11-2026), las páginas Finals y Results (*resources*) de Triage, el *scoreboard* de Lift (DLC-1) y la noticia de premios de Lift.
- Artículos: se comprobaron con la API de arXiv (incluido el texto completo de MonoRace), Crossref y OpenAlex.
- No eran accesibles a2rl.io, la prensa, las webs de las competiciones universitarias, la Comisión Europea, EURAXESS, ERC, SESAR, Xunta, INTA, CATEC ni las universidades. Todo lo que depende de ellas queda **[sin verificar]**.

**Verificado (unos 22 elementos).**
- XPRIZE Wildfire:
  - Bases: 11 M$ (7 M$ en grandes premios, 3 M$ en hitos y 1 M$ de bonus) y 3,5 M$ previstos para el ganador de cada *track*.
  - Los cinco finalistas del 29-01-2026 y la descripción de Anduril (Sentry y Ghost-X).
  - La final de junio de 2026 en Nenana: dos semanas, 1 000 km², 10 minutos, fuegos señuelo y solo tres finalistas presentes.
  - Premios del 23-09-2026 (4,55 M$ en total): Anduril, 1,2 M$ más 1 M$ de bonus; Dryad, 800 000 $; AURA Foresight, 500 000 $.
  - Track A: 1,05 M$ entre cinco equipos; SIRIUS, 500 000 $.
  - El gran premio de 3,5 M$ no se concedió completo.
- XPRIZE Rainforest: fechas, lugar, los cuatro premiados con sus cantidades, y las más de 250 especies y 700 taxones de Limelight.
- DARPA Triage:
  - Final terminada el 13-11-2026 y resultados publicados el 16-11-2026.
  - Systems: RoboScout, 1,5 M$; DART, 500 000 $. Data: Disruptors, 1 M$; OCA-SENTINEL, 300 000 $.
  - *Technical capabilities*: UAS-DTU, 300 000 $; Guardian Angel, 150 000 $. Más los premios por prueba concreta.
- DARPA Lift:
  - Terminó el 9-08-2026 en el National Museum of the U.S. Air Force; 489 solicitudes, 225 equipos válidos y 132 invitados.
  - AVIDrone: 29 lb y 112 lb, 3,84:1, 1,25 M$. MTech Operations y Xtreme Aerial Concepts, 2.º y 3.º.
  - DefendTex: 9,63:1 sin ronda puntuada y 500 000 $ en la categoría subjetiva.
  - La regla de la mitad del premio por quedarse por debajo de 4:1.
- Artículos:
  - CERBERUS (*Field Robotics* 4:249–312, 2024, revisado por pares).
  - MonoRace (*Science Robotics* 11(119), eaee9250, 2026, revisado por pares; *preprint* arXiv 2601.15222), con sus cifras: 28,23 m/s, 16,56 s, 11 puertas de 1,5 m, G&CNet a 500 Hz y PnP con dos puertas.
  - Aerostack2 (arXiv 2303.18237, *preprint*).
  - Referencia de Swift (Kaufmann et al., *Nature* 2023), tomada de la bibliografía de MonoRace.
- A2RL temporada 1: fecha (11–12 de abril de 2025), cámara *rolling shutter* única con IMU, Jetson Orin NX y bolsa de 1 M$, según el *preprint* de MonoRace.

**Corregido.**
- DARPA Triage: la supuesta «contradicción» entre las páginas Finals y Results no existía. Finals da la categoría *Technical capabilities* de la final de 2026 (UAS-DTU y Guardian Angel). Results da el Challenge Event 2 de 2025 (Coordinated Robotics y UAS-DTU). Además, la categoría de «plataformas autónomas» de la final es la que ganaron RoboScout y DART.
- DARPA Lift: el premio de AVIDrone (1,25 M$) es la mitad del premio completo, según las reglas. Las dos versiones de la prensa eran compatibles.
- DARPA Lift: el peso y la carga son 29 lb y 112 lb (≈13,2 kg y ≈50,8 kg), no 13,3 kg y 51 kg.
- DARPA Lift: DefendTex «no completó una ronda puntuada», no «el recorrido», y recibió 500 000 $.
- XPRIZE Wildfire:
  - Lo de Dryad (800 000 $) ya no es solo una afirmación de la empresa; lo confirma XPRIZE.
  - En la final solo compitieron tres finalistas, no los cinco anunciados.
  - El Track B repartió 2,5 M$ entre puestos, más 1 M$ de bonus.
- MonoRace: se añaden los datos de la publicación en *Science Robotics* (título distinto del de arXiv).
- CERBERUS: se añade la versión publicada (antes «no se pudo leer»).
- Swift: se precisa que usaba odometría visual-inercial estéreo y supervisión de captura de movimiento.
- Inferencias: se matiza que en XPRIZE Wildfire el umbral de detección de 10 minutos lo cumplió AURA Foresight según XPRIZE, y que lo de la supresión es una explicación de la prensa.
- Gaps: se resuelve la contradicción de DARPA y queda casi resuelto el *track* del premio de Bristol (con toda probabilidad, AURA Foresight en el Track B).

**Sigue sin verificar (unos 60 elementos).**
- Sección 1, explicaciones de prensa:
  - XPRIZE Wildfire: que nadie suprimiera del todo el fuego y que Anduril repitiera la prueba.
  - La composición de AURA (Sheffield, Bristol y Fire Foresight).
  - Los usos del dron de Limelight citados por la prensa (balsas, lidar, muestras de agua).
- Sección 1, DARPA Triage: fecha de inicio de la final (5 de noviembre); afiliación de RoboScout a la University of Maryland y su enfoque (UAV más Spot, revaluación de víctimas); procedencia india de UAS-DTU.
- Sección 1, DARPA Lift: fecha de inicio (4 de agosto); «más de 70 equipos»; nombre «Katana» y «rotor único».
- Sección 1, carreras y otros retos:
  - A2RL temporada 1: 14 equipos y prohibición explícita de LiDAR, estéreo y GPS.
  - A2RL temporada 2 entera; CVAR-UPM 2.º en la Silver Race; A2RL temporada 3.
  - Anduril AI Grand Prix entero; MBZIRC; el supuesto XPRIZE de Google, movido a «Gaps» como probablemente erróneo.
- Secciones 2, 3 y 4 enteras (salvo Aerostack2):
  - IMAV, SUAS, IMechE, Air Cargo Challenge, Leonardo, SAFMC, ICRA, IROS, ELROB, EnRicH y ERF.
  - Horizon Europe Cluster 3, MSCA PF y DN, ERC StG, SESAR y euROBIN.
  - CIAR, Civil UAVs Initiative, Iniciativa Estratégica, CAG, UVigo, Pladiga, Centinela Gallego, DroneSafeBox, Marine Instruments, CATEC, GRVC y CVAR-UPM (A2RL).
- Sección 5: TII Racing y resultados de A2RL 2026; *keynote* de ICRA 2026; trabajo reciente de UZH RPG y de los demás laboratorios.

**Referencias inexistentes o erróneas.** No se encontró ninguna referencia inventada. Errores corregidos: la falsa contradicción de DARPA Triage (era una mala lectura de dos eventos distintos), el peso y la carga de AVIDrone en kilos, la descripción del resultado de DefendTex y el reparto del Track B de XPRIZE Wildfire. El «XPRIZE de 5 M$ con Google para vehículos todoterreno» se ha movido a «Gaps» como probablemente erróneo. La página de competiciones de xprize.org no tiene ningún premio de vehículos autónomos; el único XPRIZE activo de 5 M$ con Google es *XPRIZE Quantum Applications* (Google Quantum AI).
