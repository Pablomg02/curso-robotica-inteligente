# Apuestas de frontera de los financiadores de alto riesgo y de las listas de vigilancia tecnológica (2023–2026, estado a diciembre de 2026)

> **Nota de método (léela antes de usar estas notas).**
> - **darpa.mil y xprize.org** se leyeron enteras con `curl` (sitemap, páginas de programa y notas de prensa). Lo que viene de ahí lleva **[verificado: darpa.mil]** o **[verificado: xprize.org]** y se ha comprobado en el texto de la página.
> - **Science Robotics** se verificó con las API de Crossref y OpenAlex (metadatos y resumen): **[verificado: Crossref/OpenAlex]**.
> - Todo lo demás (ARIA, EIC, SPRIN-D, NSF, NASA, ESA, JST, MIT Technology Review, WEF, Nature, PitchBook) está en hosts bloqueados. Esas cifras salen **solo del extracto que devuelve el buscador** de la página citada, y van marcadas **[extracto de búsqueda]**. Son coherentes entre fuentes salvo donde se indica, pero conviene abrir la fuente primaria antes de publicarlas.
> - Las páginas de programa de DARPA casi nunca publican presupuesto. Solo se dan cifras cuando aparecen en la fuente (premios, convocatorias). Se han hecho 25 búsquedas web.
> - Contexto para leer darpa.mil en 2026: las páginas llaman «Department of War (DOW)» al Departamento de Defensa. Algunas notas citan la Executive Order 14434, que obliga a usar el término *super intelligence*; por ejemplo, el programa AIR pasó de llamarse «Artificial Intelligence Reinforcements» a «Adaptive Injection of Reconfigurable Super-Intelligence» el 12 de noviembre. La página no da el año; por el contexto, probablemente 2026. **[verificado: darpa.mil]**
> - Por petición expresa, estas notas **no** se orientan hacia *belief states* ni *world models*. Si una lista de vigilancia nombra esos temas, se recoge el dato sin más y se marca.

---

## 1. DARPA: programas 2023–2026 en robótica, autonomía, materiales y fabricación, espacio, microsistemas, enjambres y vehículos aéreos

### Takeaway
En 2023–2026 DARPA apuesta en tres frentes:
- **Física nueva para volar:** control de vuelo sin superficies móviles, despegue vertical con velocidad de reactor, drones que cargan 4 veces su peso, vuelo a vela autónomo y aerofrenado orbital.
- **Construir y reparar en el espacio:** NOM4D hizo en 2026 el primer montaje automático en órbita, y RSGS lanzó el primer servicio robótico comercial a GEO.
- **Mover la inteligencia del software al hardware:** en abril de 2026 abrió una RFI sobre «inteligencia física» en los materiales de los robots, y en 2026 lanzó DICE, sobre colectivos de agentes descentralizados.

Varios programas grandes de autonomía terrestre y de evaluación ya han terminado: RACER, Triage Challenge, ASIMOV, Liberty Lifter.

### Cited Findings

**Robótica: hacia la «inteligencia física» en los materiales (la señal más nueva)**
- **RFI «Rethinking robotics with physical intelligence»** (29 abr 2026; Special Notice DARPA-SN-26-76; Multi X Office; PM Julian McMorrow):
  - Objetivo: definir «una nueva clase de materiales capaces de sentir, adaptarse y actuar de forma entrelazada en tiempo real, sin depender de cómputo externo continuo ni de enlaces de comunicación».
  - Dos áreas: (1) actuación y sensado integrados en el mismo sustrato, incluida parte del control; (2) «cómputo de lazo cerrado dinámico y adaptativo» dentro de los propios materiales.
  - DARPA dice que el factor limitante «suele ser el hardware, no el software».
  - No le interesan las mejoras incrementales ni la forma humanoide: busca diseños «más pequeños, más grandes, más blandos o estructuralmente no convencionales».
  - Las respuestas se cerraron el 27 may 2026; hubo un taller por invitación en verano de 2026.
  - Cita del PM: «Today's robots are often limited by the need to sense, process, and act as separate steps».
  - — [DARPA, 29 abr 2026](https://www.darpa.mil/news/2026/rethinking-robotics) **[verificado: darpa.mil]**
- **DICE** (Decentralized Artificial Intelligence through Controlled Emergence; IPTO; PM Susmit Jha; solicitud HR001126S0010):
  - Teoría y algoritmos de coordinación descentralizada y «control local de la inferencia» para colectivos heterogéneos de agentes de IA que ejecuten misiones largas en entornos disputados.
  - Busca que el colectivo resista la pérdida de agentes y la aparición de agentes «rebeldes».
  - Usa teoría de sistemas autoorganizados y consenso distribuido.
  - Solo se trabaja en simulación; no se despliegan sistemas reales.
  - — [DARPA DICE](https://www.darpa.mil/research/programs/decentralized-artificial-intelligence-through-controlled-emergence) **[verificado: darpa.mil]**
- **FunCC** (Fundamentals of Complex Collectives, DSO): principios de sistemas complejos autoorganizados y resilientes. Su objetivo era predecir el comportamiento global a partir de reglas locales y estudiar el compromiso entre precisión, rapidez y resiliencia. **Terminado.** — [DARPA FunCC](https://www.darpa.mil/research/programs/fundamentals-of-complex-collectives) **[verificado: darpa.mil]**
- **TIAMAT** (Transfer from Imprecise and Abstract Models to Autonomous Technologies; IPTO; PM Susmit Jha; solicitud DARPA-PS-23-13; nota del 17 oct 2023):
  - Hipótesis: entrenar en muchas simulaciones de baja fidelidad transfiere la autonomía mejor que una sola simulación de alta fidelidad, con el objetivo de una autonomía lista «el mismo día».
  - Dos fases de 18 meses: primero de simulación a simulación (*sim-to-sim*), después de simulación al mundo real (*sim-to-real*), cada una con su competición.
  - — [Programa](https://www.darpa.mil/research/programs/transfer-from-imprecise); [nota](https://www.darpa.mil/news/2023/modeling-simulation-autonomy) **[verificado: darpa.mil]**
- **LINC** (Learning Introspective Control; IPTO; BAA HR001121S0036):
  - Introspección por *machine learning*: el sistema compara su comportamiento medido con un modelo aprendido de sí mismo y actualiza la ley de control en tiempo real tras daños o cambios no previstos.
  - Aplicaciones: vehículos terrestres, barcos, enjambres de drones y robots.
  - El programa viene de 2021; no es nuevo del periodo 2023–2026.
  - — [DARPA LINC](https://www.darpa.mil/research/programs/learning-introspective-control) **[verificado: darpa.mil]**
- **RACER** (Robotic Autonomy in Complex Environments with Resiliency):
  - Una «pila» de autonomía off-road independiente de la plataforma, sin GPS ni mapas previos.
  - Fase 2 (abr 2024): RACER Heavy Platform, vehículo de cadenas de 12 t.
  - «Approaches its conclusion» (14 ene 2026).
  - Demostración en Fort Knox el 15 oct 2026, con cuatro UGV autónomos y control humano.
  - — [Fase 2](https://www.darpa.mil/news/2024/racer-second-phase); [cierre](https://www.darpa.mil/news/2026/racer-finish-line); [Fort Knox](https://www.darpa.mil/news/2026/autonomous-vehicles-deliver) **[verificado: darpa.mil]**
- **ASIMOV** (Autonomy Standards and Ideals with Military Operational Values): *benchmarks* cuantitativos de la dificultad ética de escenarios de autonomía. Siete contratos (19 dic 2024). No desarrolla sistemas autónomos. **Terminado.** — [Programa](https://www.darpa.mil/research/programs/autonomy-standards-and-ideals-with-military-operational-values); [nota](https://www.darpa.mil/news/2024/asimov-approaches) **[verificado: darpa.mil]**
- **Robótica médica autónoma:**
  - **MASH** (Medics Autonomously Stopping Hemorrhage, 8 sep 2025): robots guiados por sensores e IA que localizan y detienen hemorragias internas del torso con poca ayuda humana, para estabilizar al herido 48 h o más. — [DARPA, 8 sep 2025](https://www.darpa.mil/news/2025/sensor-guided-robots-could-boost-lifesaving-combat-casualty-care) **[verificado: darpa.mil]**
  - **DARPA Triage Challenge:** la final fue el 13 nov 2026 en Disaster City (Texas). RoboScout ganó la competición de sistemas (1,5 M$) y Disruptors la de datos (1 M$). El director, Stephen Winchell, afirma que «human-machine teams outperform every approach». **Programa terminado.** — [DARPA, 16 nov 2026](https://www.darpa.mil/news/2026/triage-finals-winners) **[verificado: darpa.mil]**
  - Hay además un *topic* STTR para enjambres de microrrobots médicos de extracción. — [DARPA, Medical Swarm Robotics STTR](https://www.darpa.mil/research/programs/medical-swarm-robotics-for-extraction-and-life-saving-interventions) **[verificado: darpa.mil]**

**Vehículos aéreos y física del vuelo**
- **CRANE / X-65** (Control of Revolutionary Aircraft with Novel Effectors):
  - X-plane controlado por *active flow control* (AFC), sin superficies de control móviles.
  - Fase 3 adjudicada a Aurora Flight Sciences el 3 ene 2024.
  - Lleva superficies convencionales como «ruedines» y luego se bloquean progresivamente.
  - — [Programa](https://www.darpa.mil/research/programs/control-of-revolutionary-aircraft-with-novel-effectors); [nota](https://www.darpa.mil/news/2024/x-65-demonstrator) **[verificado: darpa.mil]**
- **SPRINT / X-76** (con USSOCOM):
  - Objetivo: crucero a 400–450 kt y vuelo estacionario desde superficies sin preparar.
  - Fase 1: 1 nov 2023. Fase 1B: may 2024, con Aurora y Bell.
  - Fases 2 y 3: Bell. La página del programa dice «junio de 2025» y la nota del 9 mar 2026 dice «mayo de 2025»: **discrepancia de fechas**.
  - Designado X-76 y en construcción tras la *Critical Design Review* (9 mar 2026).
  - — [Programa](https://www.darpa.mil/research/programs/speed-runway-independent-technologies); [nota X-76](https://www.darpa.mil/news/2026/darpa-new-x-76-speed-of-jet-freedom-of-helicopter) **[verificado: darpa.mil]**
- **ANCILLARY → EVADE:**
  - UAS VTOL pequeño, de gran autonomía, que despega y aterriza en barcos sin infraestructura.
  - Fase Ia (22 jun 2023): nueve empresas.
  - Fase Ib (22 may 2024): seis conceptos, con el objetivo de triplicar las capacidades actuales.
  - EVADE (17 jun 2025): cinco UAS de menos de 330 lb a ensayo en vuelo, adelantando la Fase 2 prevista para finales de 2026.
  - — [2023](https://www.darpa.mil/news/2023/ancillary-vtol-x-plane); [2024](https://www.darpa.mil/news/2024/vtol-uncrewed-aerial-systems); [2025](https://www.darpa.mil/news/2025/evade-drone-capabilities-warfighters) **[verificado: darpa.mil]**
- **DARPA Lift Challenge:**
  - Anunciado el 13 nov 2025 con 6,5 M$ en premios.
  - Objetivo: diseños de dron que carguen más de 4 veces su propio peso (relación carga/peso por encima de 4:1). Hoy los multirrotores están en 1:1 o menos.
  - Requisito mínimo para competir: aeronaves de 55 lb como máximo (con su fuente de energía) que carguen al menos 110 lb en un circuito de 5 nmi, es decir, 2:1.
  - Terminó el 9 ago 2026. El mejor fue AVIDrone (helicóptero eléctrico) con 3,84:1: no llegó a 4:1.
  - DARPA sigue con *topics* SBIR de comercialización.
  - — [Anuncio](https://www.darpa.mil/news/2025/lift-challenge); [resultados](https://www.darpa.mil/news/2026/lift-challenge-awards) **[verificado: darpa.mil]**
- **Albatross:**
  - Algoritmos de vuelo a vela autónomo (térmicas y ladera) para UAS de 2 y 4 m. Según DARPA, «más que duplican» alcance y autonomía.
  - Logró un rendimiento equivalente a la *Silver Badge* de la FAI.
  - Funciona en autopilotos existentes, sin sensores nuevos.
  - Equipo: Mississippi State (Raspet), UTEP, Embry-Riddle, STR, UC Berkeley, Michigan, MORSE, SkySight, MIT, Cincinnati, PhysicsAI, Shearwater.
  - RFI abierta hasta el 17 dic 2026.
  - — [DARPA, 30 nov 2026](https://www.darpa.mil/news/2026/autonomous-soaring-flight-theory-to-reality) **[verificado: darpa.mil]**
- **AutoDIDACTS** (Automated Discovery for Design and Control of Turbulent Systems; DSO; solicitud HR001126S0008):
  - «Túneles de viento cuánticos»: simuladores de turbulencia compactos, de sobremesa, que dan datos de referencia de precisión.
  - Con ellos quiere descubrir principios de diseño aeronáutico generalizables, «de drones diminutos a vehículos hipersónicos».
  - — [DARPA AutoDIDACTS](https://www.darpa.mil/research/programs/autodidacts) **[verificado: darpa.mil]**
- **Otros:**
  - **SHEPARD / XRQ-73:** UAS de Grupo 3, híbrido eléctrico en serie, de unas 1 250 lb, con Northrop Grumman como contratista principal (24 jun 2024). — [nota](https://www.darpa.mil/news/2024/XRQ-73-X-plane)
  - **Liberty Lifter:** hidroavión de efecto suelo. Dos equipos el 1 feb 2023; **terminado**. — [programa](https://www.darpa.mil/research/programs/liberty-lifter)
  - **REMA:** autonomía de misión para drones comerciales cuando se pierde el enlace. Anunciado el 12 sep 2023; cinco contratistas el 8 feb 2024, a los 70 días hábiles. — [nota](https://www.darpa.mil/news/2024/mission-autonomy)
  - **AIR:** IA táctica más allá del alcance visual (BVR) en F-16 VENOM; vuelo con agente de IA el 16 jul 2026. — [nota](https://www.darpa.mil/news/2026/darpa-us-air-force-fly-ai-controlled-f-16)
  - Las cuatro: **[verificado: darpa.mil]**

**Espacio: fabricación, montaje y servicio en órbita (ISAM) y Luna**
- **NOM4D** (Novel Orbital and Moon Manufacturing, Materials, and Mass-efficient Design; empezó en 2022; PM Andrew Detor):
  - Feb 2025: la Fase 3 pasó de laboratorio a dos demostraciones en órbita.
  - 5 nov 2026: «the first ever demonstration of automated in-space assembly», según DARPA. Una carga de Caltech montó una celosía de material compuesto con un robot de pórtico de 3 ejes y desplegó una malla reflectante, como prueba de concepto de antenas.
  - Se lanzó en el Transporter-16 a finales de marzo de 2026, en la plataforma Vigoride de Momentus. Pasaron 15 meses de la idea al lanzamiento.
  - La meta es construir estructuras de «cientos de metros o kilómetros».
  - Queda una demostración de UIUC en la ISS: curado de resina compuesta en el espacio.
  - El programa «winds down over the next few months».
  - — [Pivote](https://www.darpa.mil/news/2025/novel-tech-space-structures); [demostración](https://www.darpa.mil/news/2026/nom4d-program-demonstrates-automated-in-space-assembly) **[verificado: darpa.mil]**
- **RSGS** (Robotic Servicing of Geosynchronous Satellites):
  - Brazos robóticos de 7 articulaciones en el Mission Robotic Vehicle de SpaceLogistics (Northrop Grumman), con el NRL.
  - Lanzado el 21 jul 2026 en Falcon 9; tarda un año en llegar a GEO.
  - DARPA lo presenta como «the first privately owned, operational in-space servicing mission in geosynchronous orbit».
  - Acuerdo con la NASA en 2024.
  - — [DARPA, 21 jul 2026](https://www.darpa.mil/news/2026/robotic-servicing-of-geosynchronous-satellites-lifts-off) **[verificado: darpa.mil]**
- **LunA-10** (10-Year Lunar Architecture):
  - Estudio de 7 meses sobre infraestructura lunar compartida: energía, minería e ISRU, comunicaciones, transporte, y construcción y robótica.
  - 14 empresas (5 dic 2023): Blue Origin, CisLunar Industries, Crescent Space, Fibertek, Firefly, GITAI, Helios, Honeybee Robotics, ICON, Nokia of America, Northrop Grumman, Redwire, Sierra Space y SpaceX.
  - Resultados iniciales el 10 may 2024.
  - **LOGIC** (11 oct 2023, administrado por JHU APL): consorcio sobre estándares de interoperabilidad lunar.
  - **LASSO:** orbitador de prospección lunar con navegación autónoma.
  - — [Selección](https://www.darpa.mil/news/2023/commercial-lunar-infrastructure); [resultados](https://www.darpa.mil/news/2024/luna-10-economy-study); [LOGIC](https://www.darpa.mil/news/2023/interoperability-lunar-infrastructure); [LASSO](https://www.darpa.mil/research/programs/lunar-assay-small-satellite-orbiter) **[verificado: darpa.mil]**
- **Anzio:** tecnologías de aerofrenado (*aero-assist*) para transferencias orbitales grandes y precisas con poco propelente: protección térmica, control, sensado atmosférico y aeroescudos ligeros. *Industry Day* el 16–17 dic 2026 (DARPA-SN-27-06). — [DARPA Anzio](https://www.darpa.mil/research/programs/anzio) **[verificado: darpa.mil]**
- **Otros (espacio):**
  - **CASTOR:** cátodos de propulsión eléctrica que funcionen con aire o agua. — [CASTOR](https://www.darpa.mil/research/programs/castor)
  - **MINOS:** materiales de baja resistencia para LEO. — [MINOS](https://www.darpa.mil/research/programs/materials-investigation-novel-operations)
  - **B-SURE:** biomanufactura en gravedad variable y con radiación cósmica; **terminado**. — [B-SURE](https://www.darpa.mil/research/programs/biomanufacturing-survival-utility-and-reliability-beyond-earth)
  - **DRACO** (cohete térmico nuclear): la página dice «This program is now complete». La prensa habló de cancelación en 2025, pero aquí **no se ha verificado**. — [DRACO](https://www.darpa.mil/research/programs/demonstration-rocket-for-agile-cislunar-operations)
  - Las cuatro páginas: **[verificado: darpa.mil]**

**Materiales, fabricación y microsistemas**
- **METALS:** la composición y la microestructura del material como variables continuas de diseño dentro de una misma pieza (22 mar 2023). — [DARPA](https://www.darpa.mil/news/2023/breaking-material-paradigm) **[verificado]**
- **AMME:** fabricación aditiva de microsistemas multimaterial con calidad de material, alta resolución y gran producción a la vez (8 mar 2024). — [DARPA](https://www.darpa.mil/news/2024/additive-manufacturing) **[verificado]**
- **Promethean Clay** (MTO; DARPA-PS-26-16): almacenamiento de energía sin carcasa rígida, con materiales que hacen a la vez de estructura y de almacén. — [DARPA](https://www.darpa.mil/research/programs/promethean-clay) **[verificado]**
- **R2** (Rapid Reconstitution, antes «Rubble to Rockets»; STO): fabricar estructuras críticas con materia prima recogida sobre el terreno, con caracterización rápida y rediseño adaptativo asistido por ML. — [DARPA](https://www.darpa.mil/research/programs/rubble-rockets-r2) **[verificado]**
- **Materiales moleculares:**
  - **MIMs:** materiales «tejidos» a escala molecular. — [MIMs](https://www.darpa.mil/research/programs/mechanically-interlocked-materials)
  - **APM:** polímeros de precisión programable, en dos fases durante 36 meses. — [APM](https://www.darpa.mil/research/programs/apm)
  - **Crystal Palace:** hacer crecer monocristales de materiales diseñados con IA. — [Crystal Palace](https://www.darpa.mil/research/programs/crystal-palace)
  - **[verificado: darpa.mil]**
- **Navegación sin GPS con microsistemas de precisión:**
  - **PINPOINT:** inercial no lineal electromecánico. — [PINPOINT](https://www.darpa.mil/research/programs/pinpoint)
  - **LeviTAS:** MEMS con masa levitada, sin anclaje. — [LeviTAS](https://www.darpa.mil/research/programs/levitated-and-trapped-accurate-microsystems)
  - **NIMBUS:** osciladores micromecánicos. — [NIMBUS](https://www.darpa.mil/research/programs/nimble-ultrafast-microsystems)
  - **It's About Time:** fabricación en serie de relojes ópticos tácticos. — [It's About Time](https://www.darpa.mil/research/programs/its-about-time)
  - **[verificado: darpa.mil]**
- **Cómputo muy eficiente — Fast and Curious:** lógica al menos 100 veces más eficiente en energía que el CMOS actual, para el borde (*edge*) y el espacio. — [DARPA](https://www.darpa.mil/research/programs/fast-and-curious) **[verificado: darpa.mil]**
- **Mar:**
  - **Deep Thoughts** (TTO; DARPA-PS-26-05): AUV pequeños para el océano profundo, diseñados en semanas o meses. — [Deep Thoughts](https://www.darpa.mil/research/programs/deep-thoughts)
  - **Manta Ray:** UUV extragrande modular; ensayos en el agua en feb–mar 2024. — [Manta Ray](https://www.darpa.mil/news/2024/manta-ray-uuv-prototype)
  - **GLUE:** adhesivos que curan bajo el agua para reparar *in situ*. — [GLUE](https://www.darpa.mil/research/programs/glue)
  - **[verificado: darpa.mil]**

**Biotecnología, materiales vivos y bioinspirados (BTO y otros)**
- **ELM** (Engineered Living Materials, programa anterior): materiales vivos que crecen *in situ*, se autorreparan y se adaptan. — [ELM](https://www.darpa.mil/research/programs/engineered-living-materials)
- **BRACE:** autorreparación bioinspirada de hormigón envejecido. — [BRACE](https://www.darpa.mil/research/programs/bio-inspired-restoration-of-aged-concrete-edifices)
- **Reefense:** arrecifes híbridos. El Kalaeloa Hybrid Reef Project (Hawái) arrancó en sep 2026 como primera demostración a gran escala en el mar. — [Reefense](https://www.darpa.mil/research/programs/reefense)
- **ICE:** moléculas bioinspiradas contra el hielo. — [ICE](https://www.darpa.mil/research/programs/ice-control-for-cold-environments)
- **Switch:** microorganismos reprogramables mientras producen (9 jul 2024). — [Switch](https://www.darpa.mil/news/2024/programmable-biomanufacturing)
- **Fleetwood:** convertir lignina en materiales estratégicos (2 mar 2026). — [Fleetwood](https://www.darpa.mil/news/2026/upgrading-biomass-waste-into-strategic-materials)
- **Convergence:** biosensores ambientales con consorcios microbianos. — [Convergence](https://www.darpa.mil/research/programs/convergence)
- Todas: **[verificado: darpa.mil]**

**IA para la ciencia (contexto)**
- **FoundSci:** modelos fundacionales para descubrimiento científico. — [FoundSci](https://www.darpa.mil/research/programs/foundation-models-for-scientific-discovery)
- **MATHBAC:** IA agéntica para la ciencia. — [MATHBAC](https://www.darpa.mil/research/programs/mathbac)
- **SI Forge:** iniciativa conjunta con la NSF y el CAISSI del NIST. — [SI Forge](https://www.darpa.mil/research/programs/si-forge)
- **[verificado: darpa.mil]**

### Inferences
- **Inteligencia en el hardware.** La RFI de abril de 2026 es la señal más clara de que DARPA busca una frontera más allá del «robot = cuerpo + red neuronal grande». Quiere sensado, cómputo y actuación fusionados en el material. Por ahora es una RFI y un taller, no un programa con presupuesto, así que está en fase muy temprana.
- **El vuelo como laboratorio de física nueva.** AFC sin superficies móviles, carga/peso por encima de 4:1, vuelo a vela autónomo, turbulencia en sobremesa, aerofrenado orbital. Son problemas de dinámica y control con mucho hardware, y la inversión privada no los cubre como cubre los drones militares.
- **El espacio pasa de demostración a servicio.** NOM4D y RSGS indican que montar y reparar en órbita sale del laboratorio entre 2026 y 2027. LunA-10 y LOGIC preparan la capa de estándares lunares.
- **Programas terminados en 2026.** RACER, Triage, ASIMOV y Liberty Lifter cierran: el desafío de autonomía *off-road* y de triaje se considera demostrado. Por eso DARPA desplaza el foco hacia el hardware y los colectivos.

### Gaps
- DARPA no publica presupuestos por programa en las páginas leídas. Habría que buscarlos en los *budget justification books* del año fiscal, que no se consultaron.
- No se encontraron programas de DARPA de 2023–2026 sobre robots de escala insecto. Los antecedentes (SHRIMP, de 2018) son anteriores al periodo, y el sitemap no muestra programas nuevos de microrrobótica salvo el STTR de enjambres médicos.
- No se ha verificado si DRACO se canceló o se «completó»: la página dice «now complete».
- Fechas de inicio de DICE, AutoDIDACTS, Promethean Clay, Deep Thoughts y Anzio: solo constan los códigos de solicitud de los años fiscales 2026 y 2027, no la fecha exacta.

---

## 2. ARIA (Reino Unido): espacios de oportunidad y programas de robótica, materiales y naturaleza

### Takeaway
ARIA es la agencia que más concentra su apuesta en el **cuerpo del robot**:
- **Robot Dexterity:** 57 M£, ya con equipos financiados.
- **Robot Locomotion:** 60 M£ y 4 años; convocatoria abierta a finales de 2026, para cualquier modo de locomoción, escala y morfología.
- Ambos están en el nuevo espacio **Adaptive Machines**.

En 2026 ARIA reorganizó su cartera en siete espacios de oportunidad interdisciplinares. Los nuevos directores de programa entrarán en mayo de 2027.

### Cited Findings
- **Robot Dexterity:**
  - ARIA lo describe con 57 M£, dentro del espacio Smarter Robot Bodies, que ahora aparece en URLs de ARIA bajo «adaptive-machines». — [ARIA, Robot Dexterity, funding](https://aria.org.uk/opportunity-spaces/smarter-robot-bodies/robot-dexterity/funding); [funded projects](https://aria.org.uk/opportunity-spaces/adaptive-machines/robot-dexterity/funded-projects) **[extracto de búsqueda]**
  - The Register (30 may 2025) informó de 23,3 M£ para nueve equipos en una primera tanda. — [The Register](https://www.theregister.com/2025/05/30/uks_darpa_invests_233_million/) **[extracto de búsqueda]**
  - Bristol e Imperial recibieron 5 M£ para codiseñar hardware y control. — [Bristol, may 2025](https://www.bristol.ac.uk/news/2025/may/aria-funding.html) **[extracto de búsqueda]**
  - Cambridge lidera tres proyectos: percepción táctil, estrategias de control y codiseño evolutivo de robots. — [Cambridge Engineering](https://www.eng.cam.ac.uk/node/8004) **[extracto de búsqueda]**
  - **Discrepancia:** una nota de Bristol de febrero de 2025 hablaba de 52 M£. — [Bristol, feb 2025](https://bristol.ac.uk/news/2025/february-/robot-dexterity-funding.html) **[extracto de búsqueda]**
- **Robot Locomotion:**
  - Programa de 60 M£ y cuatro años para «construir cuerpos de robot con nuevos métodos de locomoción», abierto a cualquier modo, escala y morfología.
  - TA1: cuerpos de robot integrados (6–8 equipos). TA2: tecnologías fundamentales (5–10 equipos). De 1 a 15 M£ por equipo.
  - Los *concept papers* se entregaban el 4 dic 2026.
  - Para las propuestas completas hay **fechas distintas según la fuente**: apertura el 15 dic 2026 en ARIA y plazo el 1 feb 2027 en Innovate UK Business Connect.
  - La *programme thesis* está fechada el 11 jun 2026 y la firma la directora de programa Jenny Read.
  - — [ARIA, Robot Locomotion (15 abr 2026)](https://aria.org.uk/insights/robot-locomotion); [programme thesis](https://aria.org.uk/media/3yglnoch/programme-thesis_robot-locomotion.pdf); [IUK Business Connect](https://iuk-business-connect.org.uk/opportunities/aria-ta1-integrated-robot-bodies-and-ta2-foundational-technologies-concept-papers/) **[extracto de búsqueda]**
- **Los siete espacios de 2026:** Programmable Physiology, Scalable Neural Interfaces, Trust Everything Everywhere, Nature-Inspired Computation, Adaptive Machines, Resilient Climate and Ecosystems y Abundant Manufacturing.
  - Adaptive Machines reúne Smarter Robot Bodies y Scoping Our Planet.
  - En ese espacio hay *opportunity seeds* como locomoción bioinspirada en el canguro, brazos flexibles y sensores multimodales.
  - — [ARIA, «Opportunity spaces: three years in»](https://ariaresearch.substack.com/p/opportunity-spaces-three-years-in); [Research Agenda](https://www.researchagenda.news/articles/aria-shakes-up-its-opportunity-spaces.html); [ARIA, opportunity seeds](https://aria.org.uk/opportunity-spaces/adaptive-machines/opportunity-seeds) **[extracto de búsqueda]**
- **Organización:**
  - Los directores de programa gestionan programas de unos 50 M£. — [ARIA en X](https://x.com/ARIA_research/status/2033501032374731258) **[extracto de búsqueda]**
  - La tercera cohorte se incorporará en mayo de 2027. — [ARIA, three years in](https://ariaresearch.substack.com/p/opportunity-spaces-three-years-in) **[extracto de búsqueda]**
  - A marzo de 2026 ARIA tenía 15 programas, tras aprobar 8 nuevos ese año. — [ARIA Annual Report 2025-26](https://aria.org.uk/media/5rfpbiun/annual-report-and-accounts-2025-26.pdf) **[extracto de búsqueda]**
- La EPFL anuncia que Josie Hughes ganó 1 M CHF de ARIA. — [EPFL](https://actu.epfl.ch/news/josie-hughes-wins-chf-1m-grant-from-aria) **[extracto de búsqueda; no se leyó el detalle]**

### Inferences
- ARIA y DARPA coinciden en 2026 en que el cuello de botella de la robótica está en el **cuerpo**: actuadores, tacto, morfología, locomoción y materiales. No lo sitúan en el modelo de IA. ARIA lo financia con dos programas de unos 60 M£ cada uno; DARPA, por ahora, con una RFI.
- Robot Locomotion acepta «cualquier escala y morfología», igual que DARPA pide diseños «no convencionales». Ninguno de los dos apuesta por el humanoide como forma.

### Gaps
- No se pudo abrir aria.org.uk. No se ha confirmado la lista completa de equipos de Robot Dexterity: un resumen de búsqueda habla de 26 equipos y no se pudo verificar.
- Tampoco el presupuesto total de ARIA ni los programas concretos de Nature-Inspired Computation, Abundant Manufacturing o Resilient Climate and Ecosystems relacionados con materiales programables o ecología.

---

## 3. EIC Pathfinder (UE): Challenges 2023–2026 y nuevo piloto de «Physical AI»

### Takeaway
Los **Pathfinder Challenges** del EIC tocan la robótica una sola vez en 2023–2026: en 2025, con **colectivos de robots autónomos para la construcción** (8 proyectos financiados). En el espacio tocan la energía solar en órbita (2023) y la sostenibilidad de la infraestructura espacial (2024): retirada de basura y reciclaje en órbita.

En 2026 la robótica sale de Pathfinder y pasa al nuevo piloto **Advanced Innovation Challenges**, con el tema «Accelerating Physical AI: Embodied Intelligence for the Next Frontier of AI-Powered Robotics».

### Cited Findings
- **2023:** cinco *challenges*: refrigeración limpia y eficiente; digitalización de arquitectura, ingeniería y construcción; nutrición de precisión; electrónica responsable; y captación de energía solar en el espacio para aplicaciones espaciales. — [Cambridge Physics funding](https://funding.phy.cam.ac.uk/36/); [CORDIS, topic 2023-01-05](https://cordis.europa.eu/programme/id/HORIZON_HORIZON-EIC-2023-PATHFINDERCHALLENGES-01-05) **[extracto de búsqueda]**
- **2024:** cinco *challenges*:
  - Solar-to-X;
  - cemento y hormigón como sumidero de carbono;
  - alternativas inspiradas en la naturaleza para envases alimentarios;
  - nanoelectrónica para dispositivos *edge* inteligentes de bajo consumo;
  - sostenibilidad y resiliencia de la infraestructura espacial de la UE: mitigación y retirada activa de basura espacial y reciclaje en órbita.
  - Unos 120 M€ y plazo el 16 oct 2024. En marzo de 2025 el EIC anunció 116 M€ adjudicados en Pathfinder Challenges; por la fecha, presumiblemente corresponden a esta convocatoria, aunque no se ha comprobado.
  - — [EIC WP 2024, Pathfinder Challenges (PDF)](https://eic.ec.europa.eu/system/files/2023-12/EIC%20WP%202024%20-%20EIC%20Pathfinder%20challenges.pdf); [EIC, 27 mar 2025](https://eic.ec.europa.eu/news/eic-pathfinder-challenges-eur116-million-awarded-pioneering-research-projects-2025-03-27_en) **[extracto de búsqueda]**
- **2025:**
  - *Challenges* confirmados: biotecnología para plantas resistentes al clima y bioproducción vegetal; dispositivos *waste-to-value*; y «Towards autonomous robot collectives delivering collaborative tasks in dynamic unstructured construction environments» (HORIZON-EIC-2025-PATHFINDERCHALLENGES-01-03).
  - Unos 120 M€ para cuatro *challenges*; plazo el 29 oct 2025.
  - Resultados (1 abr 2026): 118 M€ para 30 proyectos.
  - Para el reto de robótica, la Universidad de Stuttgart informa de 93 solicitudes y 8 proyectos financiados. Dos son suyos, SCALAR y COBRAS, con unos 4 M€ cada uno durante 3 años desde noviembre de 2026. Otro es SITEBOT, sobre montaje robótico colectivo en obras de madera.
  - — [EIC, 2025](https://eic.ec.europa.eu/eic-funding-opportunities/eic-pathfinder/eic-pathfinder-challenges-2025_en); [CORDIS 2025-01-03](https://cordis.europa.eu/programme/id/HORIZON_HORIZON-EIC-2025-PATHFINDERCHALLENGES-01-03); [EIC, 1 abr 2026](https://eic.ec.europa.eu/news/eic-awards-eur118-million-30-breakthrough-research-projects-under-eic-pathfinder-challenges-2026-04-01_en); [Innovation News Network](https://www.innovationnewsnetwork.com/eic-pathfinder-challenges-awards-e118m-to-30-research-projects/68383/) **[extracto de búsqueda]**
- **2026:**
  - Tres *challenges*: captación de energía miniaturizada (*miniaturised energy harvesting*), biotecnología para un envejecimiento saludable, y DeepRAP (razonamiento y planificación para IA cognitiva fiable). El plazo citado es el 28 oct 2026.
  - La robótica pasa al piloto Advanced Innovation Challenges (AIC), con el tema IV.1 «Accelerating Physical AI: Embodied Intelligence for the Next Frontier of AI-Powered Robotics», que incluye modelos fundacionales para robots que aprenden en tiempo real. El AIC financia por hitos y por etapas.
  - — [EIC Work Programme 2026 (PDF)](https://eic.ec.europa.eu/document/download/52598755-1351-4b54-b46b-e2682d0a3aec_en?filename=EIC-Work-Programme-2026.pdf); [euacc.ai](https://www.euacc.ai/programmes/pathfinder-challenges); [AIC Info Day](https://webgate.ec.europa.eu/circabc-ewpp/d/d/workspace/SpacesStore/1eacb619-99a9-447f-826e-0a0fd1b9053a/download); [Alientt](https://alientt.com/key-changes-in-the-eic-work-programme-2026/) **[extracto de búsqueda]**

### Inferences
- En la UE coinciden con DARPA y ARIA dos temas: el **cómputo y la energía en el borde** (nanoelectrónica *edge* en 2024, captación miniaturizada en 2026) y la **sostenibilidad del espacio** (retirada de basura y reciclaje en órbita).
- La robótica que eligió el EIC son los **colectivos para la construcción**, no los humanoides.
- Pasar «Physical AI» a un instrumento de innovación, el AIC, y no de investigación, el Pathfinder, sugiere que la Comisión ya ve los modelos fundacionales para robots más cerca del mercado que de la frontera científica.

### Gaps
- No se pudo confirmar el cuarto *challenge* de 2025. La nota del EIC habla de «biotech, AI and robotics», lo que apunta a un tema de IA, pero no se ha verificado.
- No se obtuvo la lista de proyectos de **Pathfinder Open** en robótica: CORDIS está bloqueado.
- No se verificaron los temas heredados de FET (por ejemplo, Living Machines): no se buscaron por límite de búsquedas.

---

## 4. Otras agencias: SPRIN-D, NSF, NASA NIAC, ESA y Moonshot (Japón)

### Takeaway
- **SPRIN-D** (Alemania) convoca el reto **Next Frontier Robotics** (unos 90 M€; solicitudes hasta el 22 oct 2026), para un ecosistema europeo modular de robots de trabajo físico, con una vía dedicada a componentes de hardware.
- **NSF EFRI** pasa de los sistemas vivos (2022/23) a la inteligencia con organoides (2024/25) y al **cómputo basado en ondas** (2026/27).
- **NASA NIAC** sigue premiando robots para lugares imposibles: un robot saltador para los géiseres de Encélado, robots flotantes para tubos de lava lunares, un enjambre de 10 000 femtosatélites para los anillos de Saturno y un avión eVTOL de ala fija para Marte.
- **ESA** financia montaje robótico de grandes estructuras en órbita.
- **Moonshot Objetivo 3** reorientó en 2025–2026 sus proyectos hacia robots humanoides de IA autónomos y de propósito general.

### Cited Findings
**SPRIN-D (Alemania)**
- **Next Frontier Robotics:**
  - Unos 90 M€ para hasta 15 equipos, con un máximo de 7,2 M€ por equipo. Financiación no dilutiva durante 36 meses, en cuatro etapas.
  - Dos vías: Track 1, plataformas integradas; Track 2, componentes de hardware. Los equipos deben constituir empresa.
  - Objetivo: un ecosistema europeo de robótica modular e interoperable para trabajo físico (logística, mantenimiento, construcción).
  - Solicitudes hasta el 22 oct 2026; ya cerrado.
  - En el jurado están Alin Albu-Schäffer (DLR) y Werner Kraus (Fraunhofer IPA).
  - — [SPRIN-D, Next Frontier Robotics](https://www.sprind.org/en/challenges/next-frontier-robotics); [Robotics Institute Germany](https://robotics-institute-germany.de/sprind-launches-e90-million-next-frontier-robotics-challenge/); [Cyber Valley](https://cyber-valley.de/en/news/call-for-applications-sprind-launches-next-frontier-robotics-challenge-5f912401-b06d-4ba0-8564-e06c35a78215) **[extracto de búsqueda]**
- **Next Frontier AI:** 125 M€. Diez equipos de cinco países seleccionados el 17 jul 2026, con hasta 26,5 M€ cada uno (hasta 3 M€ en la etapa 1). — [SPRIN-D, equipos](https://www.sprind.org/en/words/magazine/next-frontier-ai-teams); [tech.eu](https://tech.eu/2026/04/30/sprind-launches-eur125m-next-frontier-ai-challenge-to-back-new-ai-paradigms-in-europe/) **[extracto de búsqueda]**
- **Otros retos de SPRIN-D:**
  - Composite Learning (IA): 7 equipos, hasta 530 k€ en la etapa 1. — [SPRIN-D](https://www.sprind.org/en/words/magazine/composite-learning-team-selection)
  - Tech Metal (metales críticos): diciembre de 2025.
  - Funke «Anti-Drone Response 2.0». — [SPRIN-D Funke](https://www.sprind.org/en/actions/challenges/funke-anti-drone-response-2.0)
  - **[extracto de búsqueda]**

**NSF (EE. UU.)**
- **EFRI 2022/23** (NSF 21-615): Engineered Living Systems (ELiS) y BRAID (dinámica inspirada en el cerebro para circuitos e IA eficientes). En el año fiscal 2022 hubo 8 proyectos de ELiS y 7 de BRAID. — [NSF 21-615](https://www.nsf.gov/pubs/2021/nsf21615/nsf21615.htm?org=BIO); [NSF, bio-inspired](https://www.nsf.gov/news/nsf-invests-bio-inspired-bioengineered-systems-artificial) **[extracto de búsqueda]**
- **EFRI 2024/25 — BEGIN OI** (Biocomputing through EnGINeering Organoid Intelligence; NSF 24-508): 14 M$ para 7 proyectos de 2 M$. — [NSF](https://www.nsf.gov/news/nsf-invests-14m-bioengineered-systems-ethical-biocomputing) **[extracto de búsqueda]**
- **EFRI 2026/27 — Wave-Based Computing** (NSF 26-524): cómputo que aprovecha la dinámica de ondas. Unos 30 M$ y unas 30 ayudas (EAGER de 2 años y proyectos de 4 años). Cierra el 11 feb 2027. — [NSF 26-524](https://www.nsf.gov/funding/opportunities/efri-wbc-emerging-frontiers-research-innovation-efri-wave-based/nsf26-524/solicitation); [simpler.grants.gov](https://simpler.grants.gov/opportunity/363622) **[extracto de búsqueda]**
- La NSF y DARPA crearon juntas SI Forge (IA avanzada para seguridad nacional) con el CAISSI del NIST. — [DARPA SI Forge](https://www.darpa.mil/research/programs/si-forge) **[verificado: darpa.mil]**

**NASA NIAC (señal fuerte de frontera aeroespacial)**
- **2024:**
  - Fase I: MAGGIE, de Ge-Cheng Zha (Coflow Jet), el primer avión eVTOL de ala fija para Marte; un enjambre de naves diminutas hacia Próxima Centauri, de Thomas Eubanks (Space Initiatives); y retorno de muestras de la superficie de Venus, de Geoff Landis (NASA Glenn).
  - Fase II: seis estudios, hasta 600 k$ en dos años cada uno, entre ellos el *Pulsed Plasma Rocket*, el *Fluidic Telescope* y un ferrocarril lunar de JPL.
  - — [NASA, 2024](https://www.nasa.gov/news-release/funding-future-tech-nasa-names-2024-innovative-concept-studies); [JPL, Fase II](https://www.jpl.nasa.gov/news/nasa-doubles-down-advances-6-innovative-tech-concepts-to-new-phase/) **[extracto de búsqueda]**
- **2025:** 15 estudios de Fase I. Entre ellos LEAP (*Legged Exploration Across the Plume*), un robot saltador de Justin Yim (Universidad de Illinois) para tomar muestras de los géiseres de Encélado; además LUNGS, PULSAR (JPL) y TOBIAS. — [JPL, 2025](https://www.jpl.nasa.gov/news/nasa-awards-2025-innovative-technology-concept-studies/); [NASA NIAC Funded Studies](https://www.nasa.gov/niac-funded-studies/) **[extracto de búsqueda]**
- **2026:**
  - 18 estudios de Fase I, unos 3,2 M$ en total, hasta 175 k$ y 9 meses cada uno.
  - LUX (*Lunar Underground eXplorer*), de Gilly Elor (Stone Aerospace): robots flotantes que cartografían tubos de lava bajo el Mare Tranquilitatis.
  - Northwestern: enjambre dirigible de unos 10 000 femtosatélites para estudiar los anillos, la atmósfera y la magnetosfera de Saturno.
  - Un sistema de toma de muestras de anillos planetarios.
  - Anuncio el 29 o 30 jul 2026, según la fuente.
  - — [NASA, NIAC 2026](https://www.nasa.gov/news-release/nasa-awards-2026-innovative-technology-concepts/); [Space.com](https://www.space.com/technology/launching-10-000-tiny-femtosats-to-saturn-nasa-funds-18-futuristic-spaceflight-ideas) **[extracto de búsqueda]**

**ESA (Discovery y OSIP)**
- **Ideas OSIP implementadas en 2025:** un *Space Robotics System-Level Analysis* sobre retirada de basura y servicio en órbita (CSEM, febrero de 2025). — [ESA, Implemented OSIP ideas 2025](https://www.esa.int/articles/implemented-osip-ideas-2025) **[extracto de búsqueda]**
- **Campaña LATTICE** (grandes estructuras espaciales):
  - REALISE2: montaje robótico de estructuras orbitales con electrónica embebida, con un prototipo para probar en la ISS.
  - OSTAR-RL: aprendizaje por refuerzo para secuencias de montaje robótico.
  - — [ESA, Constructing, recycling and refurbishing satellites in space](https://www.esa.int/articles/constructing-recycling-and-refurbishing-satellites-in-space) **[extracto de búsqueda]**
- **Fabricación en órbita:** la idea OSIP I-2023-01482 (puntales de fibra de carbono con uniones de fotopolímero) y ROBOFAB (campaña de economía circular en el espacio). — [ESA, Off-Earth manufacturing campaign](https://www.esa.int/Enabling_Support/Preparing_for_the_Future/Discovery_and_Preparation/The_Discovery_Campaign_on_off-Earth_manufacturing_and_construction) **[extracto de búsqueda]**

**Moonshot R&D (Japón), Objetivo 3**
- **Dirección:** Kuniyoshi Yasuo (U. Tokio) es director de programa desde el 1 dic 2025. Sustituye a Toshio Fukuda, que lo era desde 2020. — [JST, Goal 3](https://www.jst.go.jp/moonshot/en/program/goal3/); [JST, convocatoria 2025](https://www.jst.go.jp/moonshot/en/application/202510/files/besshi3_goal3_en.pdf) **[extracto de búsqueda]**
- **Nuevos proyectos (mayo de 2026):**
  - 14 gestores de proyecto seleccionados de 53 solicitudes: 3 de 11 en investigación integrada, 4 de 23 en especializada y 7 de 19 en elemental.
  - La investigación integrada busca robots humanoides de IA autónomos y de propósito general.
  - Ejemplos: Mitsuhiro Hayashibe (Tohoku), neurorrobótica para un humanoide agrícola (año fiscal 2026); Yasuhisa Hirata (Tohoku), robots de IA adaptables.
  - — [JST, nota info1850](https://www.jst.go.jp/pr/info/info1850/pdf/info1850_en.pdf); [JST, proyecto Hayashibe](https://www.jst.go.jp/moonshot/en/program/goal3/3H_hayashibe.html) **[extracto de búsqueda]**

### Inferences
- **Robots para entornos extremos:** NIAC 2025–2026 premia robots con modos de locomoción raros (saltar, flotar en cuevas lunares, enjambres de femtosatélites). Coincide con la «locomoción en cualquier morfología» de ARIA y con el reto de Science Robotics 2026 sobre entornos extremos.
- **Cómputo no convencional:** la NSF pasa de organoides a ondas, igual que DARPA busca lógica 100 veces más eficiente, ARIA abre Nature-Inspired Computation y el EIC apuesta por el *edge* y la captación de energía. Varios financiadores apuestan a la vez por el **cómputo físico, no von Neumann**, que es justo lo que pide la RFI de DARPA sobre inteligencia física.
- **Humanoides:** Japón (Moonshot) y la industria apuestan por el humanoide de propósito general. ARIA, DARPA y SPRIN-D, con su vía de componentes, apuestan por cuerpos y componentes no humanoides. Es una divergencia clara.

### Gaps
- No se consultaron las iniciativas de robótica de la NSF de 2024–2026 (como el programa Foundational Research in Robotics) ni sus importes: no hubo búsqueda específica.
- JAXA: sin datos, no se buscó.
- La redacción oficial del Objetivo 3 de Moonshot (robots de IA que aprenden, se adaptan y conviven con humanos para 2050) no se verificó palabra por palabra.
- Lista completa de NIAC 2025 y 2026: solo se conocen algunos títulos.

---

## 5. Listas de vigilancia tecnológica: Science Robotics, MIT Technology Review, WEF, Nature y premios XPRIZE

### Takeaway
La señal más reciente y autorizada es la revisión de los retos de Science Robotics, publicada el **2 dic 2026** por su décimo aniversario. Mantiene los materiales y la fabricación y los enjambres, y añade o reformula cuatro retos:
- **diseño bioinspirado con inteligencia encarnada**;
- **autonomía de bajo consumo**;
- **robótica verde y sostenible**;
- **robots para entornos extremos**.

Las listas generalistas (MIT TR, WEF) ya consideran maduros los robotaxis, los robots que aprenden rápido y los humanoides. El WEF 2025 destaca las baterías estructurales para aviones y drones.

### Cited Findings
**Science Robotics**
- **2018:** Yang, G.-Z. et al., «The grand challenges of *Science Robotics*», *Science Robotics* 3(14), eaar7650, 31 ene 2018, 17 autores (Bellingham, Dupont, Fischer, Floridi, Full, Jacobstein, Kumar, McNutt, Nelson, Scassellati, Taddeo, Taylor, Veloso, Wang, Wood…).
  - Según el resumen, de los 10 retos, los 7 primeros son tecnologías de base, los dos siguientes son robótica social y médica, y el último es ética y seguridad.
  - Citas: 1 124 en Crossref y 1 434 en OpenAlex.
  - — doi [10.1126/scirobotics.aar7650](https://doi.org/10.1126/scirobotics.aar7650) **[verificado: Crossref/OpenAlex]**
- **2026:** Yang, G.-Z. et al., «Evolving grand challenges of robotics», *Science Robotics* 11(121), eaej7050, **2 dic 2026**, 19 autores, entre ellos Bellingham, Dupont, Fischer, Full, Goldberg, Keplinger, Kumar, Laschi, Lipson, Murphy, Nelson, Pané, Taylor y Wood.
  - Los 10 retos redefinidos: (1) nuevos materiales y esquemas de fabricación; (2) diseño bioinspirado e inteligencia encarnada; (3) autonomía de bajo consumo energético; (4) robótica de enjambre y conectada; (5) aprendizaje y autonomía con IA; (6) interfaces cerebro-máquina y simbiosis humano-robot; (7) robótica médica y microrrobótica; (8) robótica verde y sostenible; (9) robots para entornos extremos; (10) ética, seguridad e impacto social.
  - — doi [10.1126/scirobotics.aej7050](https://doi.org/10.1126/scirobotics.aej7050) **[verificado: Crossref/OpenAlex, resumen]**
- **Piezas relacionadas en Science Robotics:**
  - Strobel, Dorigo, Fritz et al., «How foundation models will revolutionize robot swarms» (29 abr 2026), doi [10.1126/scirobotics.adz1543](https://doi.org/10.1126/scirobotics.adz1543).
  - Dupont, Değirmenci et al., «The grand challenges of learning medical robot autonomy» (30 jul 2025), doi [10.1126/scirobotics.adz8279](https://doi.org/10.1126/scirobotics.adz8279).
  - Burden, Libby, Jayaram et al., «Why animals can outrun robots» (24 abr 2024), doi [10.1126/scirobotics.adi9754](https://doi.org/10.1126/scirobotics.adi9754).
  - **[verificado: OpenAlex]**

**MIT Technology Review, 10 Breakthrough Technologies**
- **2025:** la lista incluye **Robotaxis** y **Fast-learning robots** (robots que aprenden tareas nuevas más rápido gracias a la IA generativa), además de Vera C. Rubin Observatory, búsqueda con IA generativa, modelos de lenguaje pequeños, combustible de aviación más limpio, prevención del VIH de acción prolongada, acero verde, remedios contra los eructos del ganado y terapias con células madre. Un resumen añade «virtual power plants», con lo que salen 11 elementos: **conteo dudoso**. — [MIT TR, nota de prensa 2025](https://prnewswire.com/news-releases/mit-technology-review-releases-the-2025-list-of-10-breakthrough-technologies-302343103.html); [eWeek](https://www.eweek.com/news/mit-breakthrough-tech-2025/) **[extracto de búsqueda]**
- **2026** (12 ene 2026, 25.ª edición):
  - Entradas confirmadas en los extractos: centros de datos de IA a hiperescala, nuclear de nueva generación, baterías de ion-sodio, estaciones espaciales comerciales, edición génica personalizada, «resurrección» de genes, *generative coding*, compañeros de IA e interpretabilidad de LLM.
  - Los **robots humanoides** aparecen en la página, según un extracto como «winner». **No queda claro** si están entre los 10 o son la votación de lectores.
  - — [MIT TR, 2026](https://www.technologyreview.com/2026/01/12/1130697/10-breakthrough-technologies-2026/); [NPR](https://www.npr.org/2026/01/16/nx-s1-5675328/tech-list-2026-ai-space) **[extracto de búsqueda]**

**WEF, Top 10 Emerging Technologies**
- **2025** (24 jun 2025): incluye **baterías estructurales de material compuesto**, que se prueban en aviones y drones, y **sensado colaborativo** (vehículos, tráfico y emergencias coordinados en tiempo real). Horizonte de impacto: 3 a 5 años. — [WEF, 2025](https://www.weforum.org/stories/2025/06/from-safer-cities-to-healthier-lives-the-top-10-emerging-technologies-of-2025-aeb86116bf/) **[extracto de búsqueda]**
- **2026** (23 jun 2026, 14.ª edición): *everything-to-grid*, extracción directa de litio, materiales de enfriamiento radiativo pasivo, destrucción de PFAS, fermentación de precisión, liberación de fármacos con exosomas, simulación cuántica para fármacos, *world models* y criptografía basada en retículos. El 7.º elemento no salió en los extractos. *(Nota: los world models quedan fuera de las recomendaciones por petición expresa; se recogen solo como dato.)* — [WEF, 2026](https://www.weforum.org/publications/top-10-emerging-technologies-of-2026/); [WEF, historia](https://www.weforum.org/stories/2026/06/the-top-10-emerging-technologies-of-2026/) **[extracto de búsqueda]**

**Nature, «Seven technologies to watch»**
- **2025** (23 ene 2025): incluye los **laboratorios autónomos** (*self-driving labs*) y la computación fotónica. — [Nature, 2025 (PDF)](https://media.nature.com/original/magazine-assets/d41586-025-00075-6/d41586-025-00075-6.pdf) **[extracto de búsqueda]**
- **2026** (22 ene 2026): incluye computación cuántica, terapias con ARNm y meteorología y climatología con IA. — [Nature, 2026](https://media.nature.com/original/magazine-assets/d41586-026-00188-6/d41586-026-00188-6.pdf) **[extracto de búsqueda]**

**Premios XPRIZE**
- **Wildfire:** 11 M$, 2023–2026. Pide detectar y caracterizar incendios de alto riesgo en 10 minutos o menos y **apagarlos de forma autónoma**, desde tierra, aire o espacio. Tiene dos vías: detección desde el espacio y respuesta autónoma. Los premiados se anunciaron el 23 sep 2026. — [XPRIZE Wildfire](https://www.xprize.org/competitions/wildfire) **[verificado: xprize.org]**
- **Rainforest:** 10 M$, 2019–2024. Ganó Limelight Rainforest con tecnología desplegada desde dron (bioacústica, imágenes de insectos y eDNA): 250 especies y 700 taxones únicos en 24 h. — [XPRIZE Rainforest](https://www.xprize.org/competitions/rainforest) **[verificado: xprize.org]**

### Inferences
- **Lo que la revisión de 2026 deja ver.** El resumen de 2018 nombraba la robótica social y la médica como los dos retos de aplicación. En 2026 la robótica social ya no aparece como reto propio; queda absorbida en «simbiosis humano-robot» e «impacto social». La médica se une a la microrrobótica. Aparecen con nombre propio la «inteligencia encarnada», la «autonomía de bajo consumo», la «robótica verde y sostenible» y los «entornos extremos». Son justo los temas en que coinciden la RFI de DARPA, ARIA Locomotion y NIAC. Para una comparación reto a reto hace falta el texto completo de 2018.
- **Lo que las listas generalistas dan por maduro.** MIT TR y WEF ponen ya los robotaxis, los robots que aprenden rápido y los humanoides, es decir, en fase de despliegue. La frontera temprana habría que buscarla en lo que **no** sale en esas listas: materiales activos, locomoción no convencional y cómputo físico.

### Gaps
- No se verificó la lista exacta de los 10 retos de 2018: el resumen solo da la estructura 7 + 2 + 1. La comparación detallada entre 2018 y 2026 requiere el texto completo (science.org está bloqueado).
- MIT TR 2024: no se buscó si incluía algún tema de robótica.
- WEF 2024: no se verificó.
- Las listas completas de Nature 2025 y 2026 no se obtuvieron.

---

## 6. Señales privadas: a dónde fue el capital riesgo en robótica (2024–2026)

### Takeaway
El capital riesgo en robótica y *physical AI* se duplicó en 2025: según PitchBook, 27,6 mil M$ frente a 13,7 mil M$ en 2024. Se concentra en dos áreas ya **saturadas**:
- **defensa y drones autónomos**: unos 6,2 mil M$ en drones autónomos en los últimos 12 meses;
- **humanoides**: rondas de cientos de millones a mil millones.

Las agencias de riesgo, en cambio, financian cuerpos no humanoides, materiales activos y espacio.

### Cited Findings
- **PitchBook:**
  - Robótica y *physical AI*: récord de 27,6 mil M$ en 1 009 operaciones en 2025, frente a 13,7 mil M$ en 851 operaciones en 2024.
  - Robótica de defensa y seguridad: 8 mil M$ en 234 operaciones en 2025 (+139 %).
  - Drones autónomos: unos 6,2 mil M$ en 169 operaciones en los últimos 12 meses.
  - — [PitchBook](https://pitchbook.com/news/articles/drone-deals-fueled-vcs-139-surge-into-defense-robotics) **[extracto de búsqueda; cifras de PitchBook]**
- **Rondas de humanoides en 2025** (cifras de las empresas, recogidas por *trackers*): Figure AI, Serie C de 1 000 M$ (sep 2025); Apptronik, Serie A de 350 M$; Agility Robotics, Serie C de 162 M$. — [Mekawire, 2025](https://mekawire.com/invest/2025) **[extracto de búsqueda]**
- Benzinga (dic 2026) cifra en 50,4 mil M$ lo captado por *startups* de robótica «hasta septiembre», de Anduril a Unitree. El periodo y el alcance son distintos, así que **no es comparable** con PitchBook. — [Benzinga](https://www.benzinga.com/markets/private-markets/26/12/63895459/from-anduril-to-unitree-robotics-startups-attract-50-billion-as-vc-investors-chase-physical-ai) **[extracto de búsqueda]**
- Las agencias también van hacia la comercialización. DARPA conecta a los equipos del Lift Challenge con inversores a través de su Commercial Strategy Office. RSGS deja a SpaceLogistics la explotación comercial. — [DARPA, Lift](https://www.darpa.mil/news/2026/lift-challenge-awards); [DARPA, RSGS](https://www.darpa.mil/news/2026/robotic-servicing-of-geosynchronous-satellites-lifts-off) **[verificado: darpa.mil]**

### Inferences
- **Saturado** (mucho capital privado y en las listas generalistas): humanoides, drones de defensa y antidrones (SPRIN-D tiene un Funke antidrones), robotaxis y modelos fundacionales para robots (el EIC ya los trata como innovación, no como investigación).
- **Temprano** (casi solo financiación pública de alto riesgo, poco capital riesgo visible): inteligencia física en materiales, locomoción no convencional, montaje robótico en órbita, cómputo físico (ondas, fotónica, lógica de muy bajo consumo), aeronaves con control por flujo activo y vuelo a vela autónomo, y colectivos robóticos para construir.

### Gaps
- No hay datos de Crunchbase ni un total anual de 2025 para humanoides. Las cifras de rondas son afirmaciones de las empresas recogidas por *trackers*, no verificadas en la fuente primaria.
- No hay desglose europeo de capital riesgo en robótica.

---

## 7. Síntesis: temas en los que coinciden varios financiadores independientes

### Takeaway
Los temas en que más financiadores independientes coinciden entre 2023 y 2026 son cinco:
1. **El cuerpo del robot como frontera:** materiales con inteligencia física, destreza, locomoción y morfología libre. Lo financian DARPA, ARIA, SPRIN-D y el EIC, y lo recoge Science Robotics 2026.
2. **Construir y reparar en el espacio:** DARPA, ESA, el EIC y NASA NIAC.
3. **Colectivos y enjambres:** DARPA, el EIC, NIAC y Science Robotics.
4. **Cómputo y energía en el borde, con cómputo físico:** DARPA, NSF, ARIA, el EIC y Science Robotics.
5. **Física nueva del vuelo:** DARPA y NIAC, con el WEF señalando las baterías estructurales.

Los materiales vivos y biohíbridos tienen financiación sostenida (DARPA BTO, NSF), pero se orientan más a infraestructura y biomanufactura que a robots.

### Cited Findings
(Cada fila remite a las fuentes de las secciones 1–6.)
- **Cuerpo del robot, materiales e inteligencia física:**
  - DARPA, RFI de inteligencia física (abr 2026) [§1];
  - ARIA, Robot Dexterity (57 M£) y Robot Locomotion (60 M£, 2026) [§2];
  - SPRIN-D, Next Frontier Robotics, vía de componentes de hardware (unos 90 M€) [§4];
  - EIC, AIC «Physical AI» (2026) [§3];
  - Science Robotics 2026, retos 1, 2 y 3 [§5].
  - Estado: **temprano** en materiales y morfología; **saturado** en el humanoide integrado [§6].
- **ISAM, espacio y Luna:**
  - DARPA NOM4D (primer montaje automático en órbita, 2026), RSGS (lanzado en jul 2026), LunA-10/LOGIC y Anzio [§1];
  - ESA LATTICE (REALISE2, OSTAR-RL) y OSIP [§4];
  - EIC 2023 (energía solar en el espacio) y 2024 (infraestructura espacial, reciclaje en órbita) [§3];
  - NIAC (LUX, LEAP, femtosatélites, ferrocarril lunar) [§4].
  - Estado: **de temprano a demostración**; el servicio en GEO pasa a ser comercial.
- **Colectivos y enjambres:**
  - DARPA DICE (2026), FunCC (terminado) y STTR de enjambres médicos [§1];
  - EIC 2025, colectivos de robots para la construcción (8 proyectos) [§3];
  - NIAC 2026, 10 000 femtosatélites [§4];
  - Science Robotics, reto 4 y el artículo de 2026 sobre enjambres y modelos fundacionales [§5];
  - WEF 2025, sensado colaborativo [§5].
  - Estado: **intermedio**.
- **Cómputo y energía para la autonomía en el borde:**
  - DARPA Fast and Curious y Promethean Clay [§1];
  - NSF EFRI Wave-Based Computing y BEGIN OI [§4];
  - ARIA Nature-Inspired Computation [§2];
  - EIC 2024 (nanoelectrónica *edge*) y 2026 (captación miniaturizada) [§3];
  - Science Robotics 2026, reto 3 [§5];
  - WEF 2025, baterías estructurales [§5].
  - Estado: **temprano**.
- **Física nueva del vuelo y de la aeronave:**
  - DARPA X-65 (control por flujo activo), X-76, EVADE, Lift Challenge (3,84:1), Albatross (más del doble de alcance) y AutoDIDACTS [§1];
  - NIAC MAGGIE (eVTOL marciano) [§4];
  - WEF 2025, baterías estructurales para drones [§5].
  - Estado: **temprano** en física y control; **saturado** en drones militares convencionales [§6].
- **Entornos extremos y servicio a la naturaleza:**
  - XPRIZE Wildfire (extinción autónoma) y Rainforest [§5];
  - DARPA Deep Thoughts, GLUE y Reefense [§1];
  - NIAC LUX y LEAP [§4];
  - Science Robotics 2026, retos 8 y 9 [§5].
  - Estado: **intermedio**.
- **Materiales vivos, biohíbridos y bioinspirados:**
  - DARPA ELM, BRACE, ICE, Switch, Convergence y B-SURE [§1];
  - NSF EFRI ELiS y BEGIN OI [§4];
  - Science Robotics 2026, reto 2 («bioinspired design») [§5].
  - Estado: **temprano en robótica**. La financiación va a materiales e infraestructura, no a robots biohíbridos.
- **Autonomía médica:**
  - DARPA MASH, Triage (terminado), ICU-in-a-Box y SWiFT [§1];
  - Science Robotics, reto 7 y el artículo de 2025 [§5].
  - Estado: **intermedio**.
- **Ciencia autónoma:**
  - DARPA FoundSci, MATHBAC, Crystal Palace y AutoDIDACTS [§1];
  - Nature 2025, *self-driving labs* [§5].
  - Estado: **saturado en la parte de IA**; la parte robótica del laboratorio, menos.

### Inferences
- **El equivalente al aprendizaje por refuerzo de hace veinte años.** Si hay que buscar el tema del que en 2026 se habla como del RL en 2006 (pocas personas, mucha agencia y poco capital riesgo), los candidatos con más coincidencia entre financiadores independientes y menos capital privado son tres:
  - **(a) inteligencia física o computación en el material**: sensado, cómputo y actuación fusionados en materiales blandos o estructurales;
  - **(b) cuerpos robóticos con locomoción no convencional y codiseño cuerpo-control**;
  - **(c) montaje robótico autónomo de grandes estructuras en órbita.**
  - Los tres combinan electrónica, materiales, control y construcción de hardware.
- **Por qué no los humanoides ni los drones de defensa.** Son ya terrenos saturados: miles de millones de capital riesgo y presencia en MIT TR y WEF. Entrar ahí es competir con empresas, no abrir un campo.
- **Por qué no la «IA para robots» de software.** Los modelos fundacionales para robots y los robots que aprenden rápido son ya mayoritarios: el EIC los trata como innovación y MIT TR los listó en 2025.
- **Señal aeroespacial propia.** El control de vuelo por flujo activo (X-65), el vuelo a vela autónomo (Albatross), las relaciones carga/peso por encima de 4:1 y el aerofrenado orbital (Anzio) son nichos donde un ingeniero aeroespacial tiene ventaja de partida y que casi nadie fuera de DARPA y NIAC financia.
- **Vigilancia.** Conviene seguir qué sale del taller de DARPA sobre inteligencia física (verano de 2026): si se convierte en programa en 2027, confirmaría la apuesta. También, quiénes ganan en ARIA Robot Locomotion (propuestas a partir del 15 dic 2026) y en SPRIN-D Next Frontier Robotics.

### Gaps
- La clasificación «temprano / intermedio / saturado» es una inferencia cualitativa. No hay datos de capital riesgo desagregados por subtema, como materiales activos frente a humanoides.
- No se ha medido el volumen de publicaciones por tema, por ejemplo con OpenAlex, para contrastar «temprano» frente a «saturado». Sería un siguiente paso barato, porque api.openalex.org es accesible.
- **Hosts bloqueados** (probados una vez, HTTP 000 o DNS sin resolver): www.aria.org.uk, ariaresearch.substack.com, eic.ec.europa.eu, cordis.europa.eu, www.sprind.org, www.nsf.gov, www.nasa.gov, www.esa.int, www.jst.go.jp, www.science.org, www.technologyreview.com, www.weforum.org, www.nature.com y www.researchagenda.news. Accesibles: www.darpa.mil, www.xprize.org, api.crossref.org y api.openalex.org.
