# Líneas de investigación en robótica robustas al progreso de la IA general, y cómo elegir un problema de doctorado duradero (a diciembre de 2026)

> **Cómo leer estas notas.** En esta sesión, la red solo dejaba usar el buscador. Las páginas primarias no se podían descargar: fallaron incompleteideas.net, rodneybrooks.com, science.org, autolab.berkeley.edu, arxiv.org, karpathy.github.io, cs.virginia.edu y jasonwei.net. El cupo de búsquedas compartido se agotó a mitad del trabajo. Por eso cada dato lleva su nivel de verificación:
> - **[E]**: extracto literal de la fuente primaria, devuelto por el buscador.
> - **[S]**: fuente secundaria (prensa, nota institucional o resumen de terceros). Úsese como «según X».
> - **[C]**: referencia ya comprobada en un tema anterior del curso (repositorio `temas/`). Se indica el tema.
> - **[NV]**: no verificado en esta sesión. Solo aparece en «Gaps» y no debe citarse sin comprobarlo antes.
> - **[verificado: …]** / **[sin verificar]**: resultado de la pasada de verificación del 6-12-2026, que sí pudo usar la API de arXiv, el texto HTML de arXiv, Crossref y OpenAlex (Semantic Scholar, con límite de peticiones). Los ensayos personales y las webs institucionales siguieron inaccesibles. Detalle en el «Registro de verificación» al final.
>
> Las citas literales van entre comillas solo cuando el extracto [E] las daba completas. Lo demás es paráfrasis. *Desde la verificación del 6-12-2026*, una cita literal solo se mantiene si su redacción exacta se comprobó en una fuente accesible; las demás pasan a paráfrasis marcada.

---

## 1. La *bitter lesson* (Sutton, 2019) aplicada a la robótica: argumentos a favor y en contra

### Takeaway
Sutton sostiene que, a largo plazo, ganan los métodos generales que aprovechan el cómputo, es decir, la búsqueda y el aprendizaje. Los modelos generalistas de robots de 2024–2026 (Open X-Embodiment, π0, Gemini Robotics) son la apuesta de la robótica por esa tesis. Brooks, Goldberg, Billard y Park la matizan. Para ellos, en robótica pesan el coste total (energía, cómputo, datos físicos), la estructura que pone el ingeniero y la falta de datos reales. A finales de 2025, la posición de consenso entre los expertos citados era que harán falta datos *y* modelos. Quién lidera, y cuándo, sigue abierto.

### Cited Findings
**La tesis original**
- **Fuente:** Rich Sutton, «The Bitter Lesson», ensayo del 13 de marzo de 2019. URL original: http://www.incompleteideas.net/IncIdeas/BitterLesson.html. Confirmado por las copias en https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf y https://www.kdnuggets.com/2020/07/bitter-lesson-machine-learning.html. [E] [sin verificar: el 6-12-2026 ni el ensayo ni las copias se pudieron abrir, y la fecha no se pudo comprobar en ninguna API]
- **Idea de apertura** (*paráfrasis*; antes iba como cita literal): según el ensayo, la mayor lección de 70 años de investigación en IA es que los métodos generales que aprovechan el cómputo son, en último término, los más eficaces, y por un amplio margen. [sin verificar la redacción exacta]
- **Las observaciones históricas en las que se basa** (*paráfrasis*; antes los dos primeros puntos iban literales): 1) los investigadores de IA han intentado a menudo meter conocimiento en sus agentes; 2) eso siempre ayuda a corto plazo; 3) a largo plazo, ese conocimiento incorporado se estanca e incluso frena el progreso; 4) el avance llega por el enfoque opuesto, que escala el cómputo con búsqueda y aprendizaje. [sin verificar la redacción exacta]
- **Los dos métodos que escalan** según el ensayo son la búsqueda y el aprendizaje. Uno de sus ejemplos es el ajedrez: la búsqueda masiva y profunda venció a Kasparov en 1997. [E, vía resumen del buscador sobre las copias] [sin verificar]

**Respuesta de Brooks: «A Better Lesson»**
- **Fuente:** Rodney Brooks, «A Better Lesson», 19 de marzo de 2019, https://rodneybrooks.com/a-better-lesson/. Los fragmentos siguientes salieron del buscador; la redacción exacta puede variar. Todo lo que sigue es paráfrasis. [E, fragmentario] [sin verificar: rodneybrooks.com inaccesible el 6-12-2026]
- **La lección que propone:** no es que «más cómputo siempre gana». Hay que tener en cuenta el coste total de cualquier solución.
- **Energía:** compara unos 2.500 W de cómputo en un coche autónomo con unos 20 W del cerebro humano.
- **Estructura humana:** el éxito de las CNN depende de diseño humano. El extremo de entrada de la red se diseña para manejar la invariancia a traslaciones.
- **Fin del escalado gratuito:** el fin del escalado de Dennard hacia 2006 hace que el consumo de las máquinas suba a medida que rinden más.
- **Fragilidad:** cita el caso de una señal de stop con cinta adhesiva que una CNN de conducción leía como límite de 45 mph.

**Brooks, 2025–2026**
- **«Why Today's Humanoids Won't Learn Dexterity»** (26 de septiembre de 2025, https://rodneybrooks.com/why-todays-humanoids-wont-learn-dexterity/). Según la cobertura, Brooks califica de pura fantasía (*paráfrasis* de la expresión que le atribuye la prensa) la idea de enseñar destreza a los humanoides con vídeos de personas. También subraya que la mano humana tiene unos 17.000 receptores táctiles y que no existe una tradición de recoger datos táctiles comparable a la de voz e imagen. [S: https://techcrunch.com/2025/09/26/famed-roboticist-says-humanoid-robot-bubble-is-doomed-to-burst ; https://roboticsandautomationnews.com/2025/10/01/pioneering-roboticist-rodney-brooks-says-humanoid-robots-matching-human-skills-is-pure-fantasy/95069] [sin verificar: ni el blog ni la prensa se pudieron abrir]
- **«Predictions Scorecard, 2026 January 01»** (https://rodneybrooks.com/predictions-scorecard-2026-january-01/). Es su octava revisión anual de las predicciones que publicó el 1 de enero de 2018, y añade cinco predicciones nuevas para 2026–2035. Según la prensa, concluye que sus predicciones han aguantado bastante bien, aunque fue algo demasiado optimista; y también según la prensa insiste en que lo que es fácil para las personas sigue siendo muy, muy difícil para los robots (*paráfrasis*; antes iban como citas en inglés). [S: https://news.yahoo.com/robotics-expert-says-ai-hype-120035508.html. La redacción exacta en el blog no se pudo comprobar.] [sin verificar]

**Goldberg y el debate de Science Robotics (agosto de 2025)**
- **El editorial:** Ken Goldberg, «Good old-fashioned engineering can close the 100,000-year "data gap" in robotics», *Science Robotics* 10(105), eaea7390, 27 de agosto de 2025, DOI [10.1126/scirobotics.aea7390](https://doi.org/10.1126/scirobotics.aea7390). Título, volumen, número y fecha confirmados por el buscador. [E] [verificado: Crossref (título, autor único, volumen, número, artículo, fecha; tipo «editorial»)]
  - **Lo que propone:** combinar la «Good Old-Fashioned Engineering» (GOFE) con métodos aprendidos sin modelo, para que robots reales recojan datos mientras hacen trabajo útil. Sus ejemplos son conducir taxis y clasificar paquetes, y cita Ambi Robotics. [E/S] [la idea central está verificada en el resumen de una línea: los métodos basados en modelos ya establecidos, o GOFE, pueden arrancar los sistemas basados en aprendizaje (OpenAlex). Los ejemplos de taxis, paquetes y Ambi Robotics: sin verificar]
  - **De dónde sale la cifra:** en una entrevista, Goldberg explica que los 100.000 años son un cálculo aproximado de cuánto tardaría una persona en leer todo el texto de internet con el que se entrenan los LLM, comparado con los datos de robot disponibles. [S: https://vcresearch.berkeley.edu/news/are-we-truly-verge-humanoid-robot-revolution ; https://cdss.berkeley.edu/news/humanoid-robots-face-challenges-gaining-real-world-skills-says-berkeley-expert] [sin verificar]
  - **Cautela:** es su forma de plantearlo, no una medida establecida.
- **El debate:** «"Data will solve robotics and automation: True or false?": A debate», *Science Robotics* 10(105), eaea7897, 27 de agosto de 2025, DOI [10.1126/scirobotics.aea7897](https://doi.org/10.1126/scirobotics.aea7897). Firman Nancy M. Amato, Seth Hutchinson, Animesh Garg, Aude Billard, Daniela Rus, Russ Tedrake, Frank Park y Ken Goldberg. Su resumen lo presenta como un debate entre investigadores destacados sobre la influencia a largo plazo de los métodos sin modelo entrenados con grandes conjuntos de demostraciones. Recoge un debate al estilo de Oxford celebrado como keynote de clausura de ICRA 2025 (Atlanta, mayo de 2025) y moderado por Goldberg. [E/S] [verificado: Crossref (referencia y lista de autores), OpenAlex (resumen). Lo de la keynote de clausura y la moderación: sin verificar]
  - **Aude Billard**, en contra de que los datos basten: los datos reales escasean, la simulación es limitada y la variabilidad de las tareas es enorme.
  - **Daniela Rus y Russ Tedrake:** datos y modelos juntos. Rus dice que la robótica real exige adaptación y que la adaptación sale de los datos.
  - **Frank Park:** sesgos inductivos físicos y biológicos que los datos solos no capturan.
  - **Animesh Garg:** combinar aprendizaje con modelos estructurados.
  - **Tedrake**, según la nota del MIT: resolver la robótica es una agenda a largo plazo, que puede llevar décadas (*paráfrasis*; antes iba como cita en inglés).
  - **Terreno común**, según la misma nota: probablemente harán falta datos y modelos, pero quién lidera, y cuándo, sigue sin decidirse.
  - [S: https://www.csail.mit.edu/news/mit-roboticists-debate-future-robotics] [las posiciones individuales: sin verificar; csail.mit.edu no se comprobó y el texto del debate no está en las API]

**La paradoja de Moravec**
- **Fuente:** Hans Moravec, *Mind Children: The Future of Robot and Human Intelligence*, Harvard University Press, 1988 (registro de la CMU: https://www.ri.cmu.edu/publications/mind-children-the-future-of-robot-and-human-intelligence). [E] [verificado: OpenAlex, a través de reseñas del libro (p. ej., *Robotica* 7(4), 1989, doi:10.1017/S026357470000686X) que dan editorial y año]
- **La idea** (*paráfrasis*; antes la primera mitad iba como cita literal de Wikipedia): Wikipedia la sitúa en las pp. 15–16. Dice que es comparativamente fácil que los ordenadores rindan como un adulto en tests de inteligencia o a las damas, y difícil o imposible darles las habilidades de percepción y movilidad de un niño de un año. [E parcial: https://en.wikipedia.org/wiki/Moravec%27s_paradox] [sin verificar: ni Wikipedia ni el libro se pudieron abrir; las páginas no se comprobaron]

**Las apuestas por escalar el aprendizaje de robots**
- **Open X-Embodiment** (arXiv:2310.08864, https://arxiv.org/abs/2310.08864; ICRA 2024, pp. 6892–6903, DOI [10.1109/ICRA57147.2024.10611477](https://doi.org/10.1109/ICRA57147.2024.10611477)). Datos de 22 robots reunidos por 21 instituciones, con 527 habilidades (160.266 tareas). El modelo RT-X entrenado con todo muestra transferencia positiva: mejora a varios robots con la experiencia de otras plataformas. [E] [verificado: arXiv API (cifras del *abstract*), Crossref (ICRA 2024)]
- **π0**, de Physical Intelligence (Black et al., arXiv:2410.24164, https://arxiv.org/abs/2410.24164; v1 del 31-10-2024, v4 del 8-01-2026; publicado en RSS 2025 según el comentario de arXiv). Un VLM preentrenado más un *action expert* que produce acciones continuas por *flow matching*, a hasta 50 Hz. [E] [verificado: arXiv API (fechas, autoría, RSS 2025), arXiv HTML («up to 50 Hz»)]
  - **Datos de preentrenamiento:** Open X-Embodiment más unas 10.000 horas propias de 7 configuraciones de robot y 68 tareas. [S: https://www.deeplearning.ai/the-batch/p0-a-machine-learning-system-for-household-robotics. El README de openpi habla de «10k+ hours».] [verificado en el propio artículo: arXiv HTML («10,000 hours of dexterous manipulation data from 7 different robot configurations and 68 tasks»)]
  - **Discrepancia:** la página de la empresa habla de 8 robots distintos y el paper de 7 configuraciones. [la parte de la empresa: sin verificar]
  - **Escala de los datos públicos**, según el resumen de una charla de AI Engineer 2025: Open X-Embodiment eran unas 3.800 h, el mayor conjunto público cuando empezaron. [S: https://ai.engineer/talks/cGLa8DsOYdk-robotics-why-now] [sin verificar]
- **Gemini Robotics** (Gemini Robotics Team, arXiv:2503.20020) [C: tema A12a] [verificado: arXiv API]. **Gemini Robotics 1.5** (arXiv:2510.03342; anunciado en el blog el 25-09-2025; la v1 de arXiv es del 2-10-2025) es un VLA multi-embodiment que intercala razonamiento en lenguaje con acciones e incorpora *Motion Transfer* entre robots. Va acompañado de Gemini Robotics-ER 1.5 como planificador. [E: https://arxiv.org/abs/2510.03342 ; https://deepmind.google/discover/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/] [verificado: arXiv API (contenido). *Corregido*: el 25-09-2025 es la fecha del blog, no la del arXiv; la fecha del blog: sin verificar]
- **Gemini Robotics 2** se anunció en julio de 2026. Es una afirmación de la empresa. [C: temas M0 y R1a, blog deepmind.google] [sin verificar en esta pasada: blog inaccesible y sin informe en arXiv con ese título]
- **«Sporks of AGI»**, de Sergey Levine (https://sergeylevine.substack.com/p/sporks-of-agi), argumenta que esquivar los datos reales es buscar lo mejor de dos mundos: el precio de la simulación o del vídeo web con la eficacia de un modelo entrenado con datos reales. Un sustituto solo iguala al original en ciertas condiciones. En sim-to-real, un diseñador humano especifica los entornos y crea los recursos, y lo que el robot aprende es producto de esas decisiones. Fecha del post no confirmada. [E fragmentario] [sin verificar]
- **Levine en mayo de 2026:** en el podcast *Automated*, sostiene que recoger datos reales no es el obstáculo imposible que muchos suponían. [S: https://www.automate.org/automation/automated-podcast-episode-sergey-levine] [sin verificar]

### Inferences
- **Lo que cada lado aporta a la tesis de Pablo.** La *bitter lesson* advierte de un riesgo: una contribución que consista en meter a mano una estructura que un modelo mayor aprenderá solo tiene vida corta. Brooks y Goldberg ponen el contrapeso. En un dron, el coste total no desaparece con más datos centralizados: energía, cómputo a bordo, latencia y datos físicos caros. Un problema duradero tiene que respetar las dos ideas: métodos que mejoren con más datos y cómputo, aplicados a restricciones que no se van.
- **Para qué sirve la cifra de Goldberg.** Los 100.000 años son un argumento retórico, no una medida. Lo robusto es la dirección del argumento: los datos de robot van por detrás del texto en varios órdenes de magnitud, y la GOFE sirve para que el robot funcione lo bastante bien como para recoger datos.

### Gaps
- No se pudo leer el texto completo de Goldberg ni el del debate. Falta el cálculo exacto (tamaño del corpus de texto, velocidad de lectura supuesta, tamaño del mayor dataset de robot) y si hubo votación final. [sigue sin verificar el 6-12-2026: solo hay metadatos y resúmenes de una línea]
- No se pudo confirmar el texto exacto de las cinco predicciones nuevas de Brooks para 2026–2035, ni si alguna trata de drones.
- **Dudosas, movidas aquí desde Cited Findings**: la fecha exacta del ensayo de Sutton (13-3-2019) y la redacción literal de sus frases; las citas en inglés atribuidas a Brooks y a Tedrake por la prensa. Todas se dejan arriba solo como paráfrasis hasta leer las fuentes.
- La cifra de «1M+ trayectorias» de Open X-Embodiment no apareció en los extractos [NV]. CrossFormer, que usa esa mezcla y más, declara 900.000 trayectorias de 20 robots [C: tema A12b, arXiv:2408.11812] [verificado: arXiv API].
- **Pista [NV]:** Sutton y Silver, «Welcome to the Era of Experience» (2025), defienden que la próxima fase de la IA aprenderá de la experiencia propia del agente y no de datos humanos. Es relevante para RL y world models, pero no se verificó en esta sesión. [sin verificar: no aparece en arXiv ni en OpenAlex]
- **Pista [NV]:** Brooks, «The Seven Deadly Sins of AI Predictions», *MIT Technology Review*, 2017. No verificado.

---

## 2. El problema de los datos en robótica, y por qué los drones tienen todavía menos

### Takeaway
Los mayores datasets abiertos de manipulación tienen cientos o pocos miles de horas: DROID, 350 h; Open X-Embodiment, unas 3.800 h según una charla. Los privados declaran unas 10.000 h (π0). Todo eso exige años de trabajo de muchos laboratorios. En drones casi no hay datos reales para modelos generalistas. Los papers de VLA aéreos de 2025–2026 hablan de «data scarcity» y «absence of benchmarks». Sus datasets son sobre todo simulados. CrossFormer «voló» un cuadricóptero sin un solo dato de cuadricóptero. La regulación (categoría abierta con VLOS por debajo de 120 m, SORA, la Part 108 todavía en propuesta) y el coste de un choque explican buena parte de la escasez. Simulación más sim-to-real, con pocos datos reales para corregir el simulador, es la vía que ha funcionado en vuelo ágil (Swift).

### Cited Findings
- **DROID** (Khazatsky et al., RSS 2024, DOI [10.15607/RSS.2024.XX.120](https://doi.org/10.15607/RSS.2024.XX.120), arXiv:2403.12945): 76.000 trayectorias de demostración, unas 350 h de interacción, 564 escenas, 52 edificios y 86 tareas. Lo recogieron 18 laboratorios de Norteamérica, Asia y Europa (50 personas en 13 instituciones) durante 12 meses, todos con el mismo robot Franka Panda. El paper advierte que los datos diversos de robot exigen «substantial investments in hardware and human labour». No da cifra de coste. [E: https://arxiv.org/abs/2403.12945] [verificado: Crossref (RSS 2024), arXiv API (76k, 350 h, 564 escenas, 12 meses, la cita), arXiv HTML (86 tareas, 52 edificios, 18 laboratorios, 13 instituciones, mismo Franka Panda). *Discrepancia*: el *abstract* de arXiv dice 84 tareas y el texto del artículo, 86]
- **π0:** unas 10.000 h propias más Open X-Embodiment (ver §1). [S] [verificado: arXiv HTML]
- **Open X-Embodiment:** 22 robots y 21 instituciones (ver §1). [E] [verificado: arXiv API]
- **Goldberg:** la «data gap» de 100.000 años. Los datos que hacen falta (vídeo junto con órdenes motoras del robot) todavía no existen a escala. [S: https://vcresearch.berkeley.edu/news/are-we-truly-verge-humanoid-robot-revolution] [la expresión del título, verificada en Crossref; la explicación: sin verificar]
- **Billard**, en el debate de ICRA 2025: los datos reales escasean y la simulación sigue siendo limitada. [S: https://www.csail.mit.edu/news/mit-roboticists-debate-future-robotics] [sin verificar]

**Drones**
- **AIR-VLA** (Jianli Sun et al., arXiv:2601.21602, *preprint*): la investigación en VLA para manipulación aérea sufre una grave «data scarcity» y una «absence of benchmarks». [E: https://arxiv.org/html/2601.21602] [verificado: arXiv HTML, introducción, redacción literal]
- **AirNav** (Hengxing Cai et al., arXiv:2601.03707, *preprint*): muchos datasets de navegación visión-lenguaje para UAV dependen de entornos simulados, usan lenguaje de plantilla y tienen poca escala. [E: https://arxiv.org/pdf/2601.03707] [verificado: arXiv HTML, introducción (paráfrasis fiel)]
- **Marco jerárquico de navegación visión-lenguaje a bordo** (VLN-AR, Yuze Wu et al., arXiv:2611.23930; **publicado** en *IEEE Transactions on Robotics*, 2026, DOI [10.1109/TRO.2026.3754505](https://doi.org/10.1109/TRO.2026.3754505)): la mayoría de los foundation models de navegación se preentrenan con datasets 2D tomados desde el suelo, que «differ drastically from UAV-centric views». Además, el cómputo a bordo limita los modelos grandes en drones pequeños. [E: https://arxiv.org/pdf/2611.23930] [verificado: arXiv HTML (cita literal), arXiv API (*journal_ref* y DOI), Crossref (T-RO 2026)]
- **Revisiones de VLN para UAV:** catálogo de simuladores, datasets y métricas en arXiv:2604.13654 (2026); «UAVs Meet LLMs» en arXiv:2501.02341 (2025), **publicada** en *Information Fusion* 122, 103158 (2025), DOI 10.1016/j.inffus.2025.103158. [E] [verificado: arXiv API, Crossref (*Information Fusion*)]
- **CrossFormer** (Doshi et al., CoRL 2024, arXiv:2408.11812): 130 M de parámetros y 900.000 trayectorias de 20 robots. Controló un Tello sin ningún dato de cuadricóptero, con puntos de paso 2D a altura fija: 0,82 de subobjetivos alcanzados frente a 0,68, en 3 ensayos. [C: tema A12b] [verificado: arXiv API (900K, 20 robots), OpenAlex (CoRL); el resto se mantiene por C]
- **Lectura del curso sobre los VLA de drones de 2025:** salvo CrossFormer, son preprints de grupos pequeños, con evaluaciones cortas, casi siempre en simulación y con inferencia en GPU de sobremesa, no a bordo. Ejemplo: CognitiveDrone, más de 8.000 trayectorias simuladas. [C: tema A12b. Es una observación del curso.] [8.000 trayectorias, verificado: arXiv API. *Actualización*: CognitiveDrone ya no es *preprint*: se publicó en IROS 2026, DOI 10.1109/IROS61738.2026.11777558 (Crossref)]
- **Swift** (Kaufmann et al., *Nature* 620(7976), 982–987, 2023, DOI [10.1038/s41586-023-06419-4](https://doi.org/10.1038/s41586-023-06419-4)): RL profundo en simulación. Para cerrar la brecha sim-to-real, recoge una pequeña cantidad de datos en el mundo real (*paráfrasis*; antes iba como cita literal) y construye con ellos modelos residuales de percepción y dinámica que hacen el simulador más realista. Ganó carreras a campeones humanos. [E: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10468397/] [verificado: Crossref (referencia), OpenAlex (resumen: combina RL profundo en simulación con datos recogidos en el mundo físico; ganó varias carreras a cada campeón). La cita literal «a small amount of data in the real world»: sin verificar (PMC inaccesible; no está en el resumen)]

**Por qué hay pocos datos de dron: la regulación**
- **Normativa europea** (Reglamento (UE) 2019/947). [C: tema R1b, fuentes EASA] [no reverificado: easa.europa.eu inaccesible]
  - **Categoría abierta:** clases C0–C4, por debajo de 120 m.
  - **Categoría específica:** autorización tras una evaluación de riesgo, la SORA. EASA incorporó SORA 2.5 a su guía el 29-09-2025 (ED Decision 2025/018/R).
  - **U-space:** zonas designadas por cada Estado.
- **EE. UU.:** la Part 108 de la FAA (NPRM del 7-08-2025, Federal Register 90, 38212–38391) quiere convertir los vuelos más allá de la vista (BVLOS) en rutina sin exenciones. Seguía sin regla final a 12-11-2026. [C: tema R1b] [no reverificado]
- **Datasets reales de vuelo que existen** [C: temas B3a/R1b/A4b] [verificado: Crossref, los tres DOI]:
  - **EuRoC MAV** (IJRR 35(10), 1157–1163, 2016, DOI 10.1177/0278364915620033).
  - **UZH-FPV** (ICRA 2019, pp. 6713–6719, DOI 10.1109/ICRA.2019.8793887).
  - **Blackbird** (IJRR 39(10–11), 1346–1364, 2020, DOI 10.1177/0278364920908331).
  - **TII:** vuelos autónomos y pilotados. [no reverificado]
  - Todos son de estimación y percepción, no de pares observación-acción para políticas generalistas.

### Inferences
- **Por qué los drones van más atrasados en datos que la manipulación.** Cada hora real de vuelo cuesta más:
  - **Riesgo:** un choque destruye el dron, y una caída daña a terceros.
  - **Regulación:** VLOS y altura en la categoría abierta; evaluación de riesgo para todo lo demás.
  - **Escala:** no hay un equivalente de «18 laboratorios con el mismo brazo».
  - **Consecuencia:** cuesta creer que el puro escalado de datos reales cierre la brecha en drones durante un doctorado (2026–2030). Es una inferencia, no un dato.
  - **Riesgo contrario:** empresas con flotas (reparto, defensa, inspección) sí acumulan horas, aunque no las publican.
- **Lo que vale en este contexto:** contribuciones eficientes en datos (sim-to-real con corrección por datos reales, como Swift; world models entrenados en simulación y adaptados) y datos reales abiertos con anotación de observabilidad parcial. Es una inferencia.

### Gaps
- No hay una estimación fiable y con fuente del total de horas de vuelo de dron disponibles en datasets públicos, ni del coste por hora de datos reales de robot.
- No se encontró ningún dato publicado del coste medio de un choque, ni del coste de recoger una hora de vuelo experimental en un laboratorio.
- No se pudo comprobar el «few minutes» de datos reales de Swift: el paper dice «a small amount». [el resumen de Nature solo dice «data collected in the physical world»; el curso da unos 50 s (C·A1)]
- **[NV]:** cifras de empresas (p. ej. Generalist AI y su GEN-0 con cientos de miles de horas) no verificadas. Si se citan, como afirmación de la empresa.

---

## 3. Lo que sigue siendo difícil con independencia del tamaño del modelo

### Takeaway
Hay cinco familias de problemas que no desaparecen al escalar:
- **Bucle cerrado en tiempo real.** π0 tarda 46 ms solo en el prellenado en una RTX 4090, cuando el paso de control a 50 Hz es de 20 ms. En un Jetson a bordo es peor.
- **Garantías y certificación.** EASA solo tiene guía para ML de niveles 1 y 2. Su primera propuesta normativa (NPA 2025-07) cubre ML supervisado y no supervisado, y deja RL, IA generativa e híbridos para más adelante. El nivel 3, la automatización avanzada, seguía en exploración en 2026. La FAA distingue IA «learned» de IA «learning».
- **Caracterizar y acotar sistemas adaptativos o no deterministas.** La National Research Council (NRC) lo señaló en 2014 como barrera para certificar, y sigue sin resolver.
- **Evaluación real con estadística.**
- **Energía y cómputo a bordo.**

Todos son problemas que los reguladores y las hojas de ruta tratan como de largo plazo.

### Cited Findings
**Latencia y cómputo**
- **π0 en una RTX 4090:** 46 ms solo en prellenar la caché KV. Con control a 50 Hz, el paso es de 20 ms. Black, Galliker y Levine (NeurIPS 2025, arXiv:2506.07339) proponen ejecución en tiempo real por trozos, que funciona con más de 300 ms de retraso. [C: temas A12a y A13] [verificado: arXiv HTML de π0 (tabla I: 14 ms de codificadores de imagen más 32 ms de pasada de la observación = 46 ms; 73 ms de inferencia total a bordo), arXiv API y HTML de RTC (NeurIPS 2025; «inference delays in excess of 300 milliseconds»)]
- **Memoria a bordo:** OpenVLA en int4 ocupa 7,0 GB medidos y CognitiveDrone pide 10 GB. Un Jetson Orin NX, habitual a bordo, tiene 8 o 16 GB compartidos. [C: tema A12b, medido o calculado por el curso]
- **Los VLA de drones de 2025** «piensan en tierra a 4–10 Hz», se evalúan poco y ninguno lleva belief ni corre a bordo. [C: tema A12b, observación del curso]
- **Falanga, Kim y Scaramuzza** (RA-L 4(2), 1884–1891, 2019, DOI 10.1109/LRA.2019.2898117, «How fast is too fast? The role of perception latency in high-speed sense and avoid»): la latencia de percepción limita la velocidad máxima segura en *sense and avoid*. [C: temas B4/R1b] [verificado: Crossref]

**Certificación en Europa (EASA)** [toda esta parte, sin reverificar el 6-12-2026: easa.europa.eu inaccesible; se mantienen las marcas originales]
- **AI Roadmap 2.0** (mayo de 2023): https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-roadmap-20. [E]
- **Concept Paper Issue 02, «Guidance for Level 1 & 2 machine learning applications»** (marzo de 2024): https://www.easa.europa.eu/en/document-library/general-publications/easa-artificial-intelligence-concept-paper-issue-2. [E]
  - Desarrolla la *learning assurance*: adapta la garantía de desarrollo a métodos que aprenden, con un proceso en W.
  - Desarrolla también la explicabilidad y la evaluación ética.
  - Introduce el nivel 2, el trabajo en equipo humano-IA: 2A y 2B.
- **Concept Paper Issue 03** (propuesta): trata el nivel 3 («advanced automation»). La consulta cerró el 12 de agosto de 2026. EASA dice que no está claro que el nivel 3 pueda tratarse como una sola entidad. [E/S: https://www.easa.europa.eu/en/newsroom-and-events/news/easa-releases-latest-issue-its-concept-paper-artificial-intelligence-comment]
- **NPA 2025-07:** primera propuesta normativa de EASA sobre IA. Crea unas especificaciones detalladas de confiabilidad de la IA (DS.AI) para IA de alto riesgo en aviación, en línea con el AI Act (Reglamento (UE) 2024/1689). [E: https://www.easa.europa.eu/document-library/notices-of-proposed-amendment/npa-2025-07 ; https://www.easa.europa.eu/newsroom-and-events/news/easas-first-regulatory-proposal-artificial-intelligence-aviation-now-open]
  - **Alcance:** ML supervisado y no supervisado. Se ampliará después a aprendizaje por refuerzo, a técnicas basadas en conocimiento y a IA híbrida y generativa.
  - **La frase clave** de una presentación de EASA: en ML, el comportamiento del modelo no se puede separar de los datos y del proceso de aprendizaje.
  - **Próximos pasos:** forma parte de la RMT.0742, con un segundo NPA previsto en 2026 para llevar el marco a los reglamentos de cada dominio.
  - **Discrepancia sobre la consulta:** 3 meses según la nota de prensa y 4 según una presentación posterior.
- **En el curso** ya se citaba el Concept Paper Issue 2. [C: tema A14]

**Certificación en EE. UU. (FAA)** [sin reverificar el 6-12-2026: faa.gov no se pudo consultar]
- **«Roadmap for Artificial Intelligence Safety Assurance», versión I** (2024; presentada al REDAC el 4-09-2024; https://www.faa.gov/media/82891). [E/S] [S: https://www.militaryaerospace.com/commercial-aerospace/article/55133130/faa-lays-out-roadmap-for-ai-safety-in-aircraft]
  - **Dos tipos de IA:** la «learned», fija tras el entrenamiento, se puede asegurar en diseño y validación, con vigilancia en servicio. La «learning», que se adapta en servicio, exige meter la garantía en el entorno operativo o en el propio proceso de aprendizaje.
  - **Enfoque:** integración gradual y documento vivo.
  - **Principios:** la prensa habla de siete principios.

**La barrera de 2014, aún vigente**
- **Fuente:** National Research Council (2014), *Autonomy Research for Civil Aviation: Toward a New Era of Flight*, National Academies Press, DOI 10.17226/18815 (https://www.nationalacademies.org/read/18815/chapter/2 ; caps. 5 y 7). [E/S, nota de prensa: https://www.eurekalert.org/news-releases/497925] [verificado: Crossref (título, editorial, 23-7-2014)]
- **Barreras más difíciles:** el proceso de certificación; la toma de decisiones de sistemas adaptativos o no deterministas; la confianza en ellos; y la verificación y validación (V&V). [sin verificar]
- **Lo que pide** (*paráfrasis*; antes iba como cita literal): metodologías para caracterizar y acotar el comportamiento de los sistemas adaptativos o no deterministas a lo largo de todo su ciclo de vida. [sin verificar la redacción exacta]

**Hojas de ruta** [sin verificar el 6-12-2026: ninguna de las URL se pudo abrir]
- **EE. UU.:** «A Roadmap for US Robotics – Robotics for a Better Tomorrow», 2024. Es la 5.ª edición, de abril de 2024, coordinada por Henrik I. Christensen (UC San Diego), con temas de IA, fuerza laboral y sostenibilidad. Su resumen ejecutivo advierte que la robótica ha dejado de ser prioridad nacional en EE. UU. [S/E parcial: https://cccblog.org/wp-content/uploads/2024/05/roadmap-2024.pdf ; https://insight.ieeeusa.org/articles/navigating-the-future-update-of-the-national-robotics-roadmap]
- **Europa:** la SRIDA de la AI, Data and Robotics Partnership (Adra), cuyo socio privado agrupa a BDVA, euRobotics, CLAIRE, ELLIS y EurAI. Su apoyo es el proyecto Adra-e (CORDIS 101070336). Las convocatorias de Horizonte Europa que la desarrollan nombran como problema la brecha europea en integración de sistemas robóticos. [S: https://cordis.europa.eu/project/id/101070336]

**Herramientas para dar garantías a políticas aprendidas** [C: tema A14] [verificado: Crossref, los tres]
- Filtros de seguridad basados en datos: Wabersich et al., *IEEE Control Systems* 43(5), 137–177, 2023, DOI 10.1109/MCS.2023.3291885.
- Certificados aprendidos de Lyapunov, barrera y contracción: Dawson, Gao y Fan, *T-RO* 39(3), 1749–1767, 2023, DOI 10.1109/TRO.2022.3232542. El curso advierte que una pérdida empírica cero solo da evidencia estadística.
- Alcanzabilidad de Hamilton-Jacobi: Bansal, Chen, Herbert y Tomlin, CDC 2017, pp. 2242–2253, DOI 10.1109/CDC.2017.8263977.

**Evaluación real con estadística**
- **RoboArena** (Atreya et al., CoRL 2025, arXiv:2506.18123): 7 políticas, 7 universidades, 612 comparaciones por parejas y 4.284 episodios. [C: tema R1a] [verificado: arXiv API (siete políticas, siete instituciones, más de 600 evaluaciones por parejas). Sin verificar por API: la sede CoRL 2025 (Semantic Scholar y OpenAlex solo recogen arXiv) y las cifras exactas de 612 y 4.284, que se mantienen por C]
- **Señal comercial:** en la GTC de marzo de 2026, NVIDIA presentó GR00T N2 como primero de RoboArena. Una tabla independiente ya sirve de argumento de venta. [sin verificar en esta pasada; afirmación de la empresa]
- **Quién publica cuántos ensayos:** la mayoría de las empresas no publica el número de ensayos (\(n\)) de sus evaluaciones. [C: tema R1a, tabla a 12-11-2026]

### Inferences
- **Certificar el aprendizaje sigue abierto.** A finales de 2026, el regulador europeo aún no tiene marco para RL ni para IA generativa, y el nivel 3 sigue en exploración. Es justo el tipo de componente que usaría una tesis con world models y políticas aprendidas. Los métodos para acotar el comportamiento de un sistema aprendido bajo observabilidad parcial seguirán siendo necesarios: ni la NRC en 2014 ni EASA en 2026 los dan por resueltos. Es una de las líneas más robustas al progreso de los modelos generales, porque el cuello de botella es institucional y de evidencia, no de capacidad. Es una inferencia.
- **Latencia, memoria y energía a bordo son restricciones físicas.** Un modelo más capaz no las relaja; en general las endurece. Es una inferencia coherente con el argumento de Brooks sobre el coste total.

### Gaps
- No se pudo leer el texto de la NPA 2025-07. Falta saber si menciona expresamente los UAS de la categoría específica y en qué estado está el segundo NPA a diciembre de 2026.
- No se encontró el texto de la SRIDA de Adra con sus retos de robótica, ni el apartado de la hoja de ruta de EE. UU. 2024 dedicado a drones o a certificación.
- No se encontraron revisiones autorizadas (NASEM u otras) posteriores a 2023 específicas de garantía de componentes aprendidos en UAS.
- Faltan cifras con fuente sobre el consumo energético del cómputo a bordo frente a la propulsión en multirrotores pequeños. En el curso está Bauersfeld y Scaramuzza 2022 (RA-L 7(2), 2953–2960, DOI 10.1109/LRA.2022.3145063, «Range, endurance, and optimal speed estimates for multicopters») [referencia verificada: Crossref] sobre alcance y autonomía, pero no se extrajo una cifra en esta sesión.

---

## 4. Cómo cambian las herramientas de IA la propia investigación

### Takeaway
En 2025–2026, los «AI scientists» ya llevan de punta a punta investigación computacional en IA:
- Sakana pasó una primera ronda de revisión en un workshop de ICLR 2025, con matices: la tasa de aceptación era alta (70 %, según el propio artículo de *Nature*) y el paper se retiró antes de la meta-revisión.
- Publicó en *Nature* en marzo de 2026. (Que su revisor automático sea comparable al humano no se pudo comprobar en el resumen.)
- Según UBC, por ahora solo trabajan en informática.

El «verifier's law» de Jason Wei da el criterio: lo fácil de verificar es lo que la IA aprende antes. La evidencia sobre productividad está mezclada: en un ensayo de METR de 2025, desarrolladores expertos fueron un 19 % más lentos con IA. Conclusión práctica: se devalúa lo que se evalúa solo en el ordenador (afinar benchmarks, pequeños cambios de arquitectura). Resiste lo que exige experimentos físicos, datos nuevos, sistemas reales o garantías.

### Cited Findings
**AI Scientist v2 (Sakana, 2025)**
- **El artículo:** Yamada et al., «The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search», arXiv:2504.08066 (*preprint*). [E: https://arxiv.org/abs/2504.08066] [verificado: arXiv API]
- **El experimento:** uno de tres manuscritos generados por IA pasó la revisión de un workshop de ICLR 2025, «I Can't Believe It's Not Better», con nota media de 6,33. Los organizadores lo sabían. [E: https://sakana.ai/ai-scientist-first-publication/] [verificado: arXiv API (tres manuscritos enviados a un workshop de ICLR; uno superó el umbral medio de aceptación humano). Sin verificar: el nombre del workshop, la nota de 6,33 y que los organizadores lo supieran (sakana.ai inaccesible)]
- **Los matices:** el paper se retiró sin meta-revisión, y la prensa matiza la afirmación de «primero». [S: https://techcrunch.com/2025/03/12/sakana-claims-its-ai-paper-passed-peer-review-but-its-a-bit-more-nuanced-than-that] [sin verificar]

**El AI Scientist en *Nature* (marzo de 2026)**
- **Referencia:** Lu, C., Lu, C., Lange, R. T., Yamada, Y., Hu, S., Foerster, J., Ha, D., Clune, J., «Towards end-to-end automation of AI research», *Nature* 651(8107), 914–919 (en línea el 25 de marzo de 2026; impreso el 26 de marzo), DOI 10.1038/s41586-026-10265-5. [E/S: https://sakana.ai/ai-scientist-nature/ ; https://www.cs.ubc.ca/news/2026/03/ai-scientist] [verificado: Crossref (autores, número, páginas, fechas). Añadidos número y páginas]
- **Qué hace:** cubre idea, código, experimentos, análisis, redacción y su propia revisión. [verificado: OpenAlex (resumen)]
- **Revisor automático:** predice decisiones de aceptación al nivel de revisores humanos. [sin verificar: no está en el resumen]
- **Escalado:** la calidad sube con mejores modelos base y más cómputo. [sin verificar: no está en el resumen]
- **Límite:** según UBC, por ahora solo investiga en informática. [sin verificar: cs.ubc.ca no se pudo consultar]
- **El listón del workshop:** tenía una tasa de aceptación del 70 %. [S] [verificado: OpenAlex, resumen del artículo de *Nature* («The workshop had an acceptance rate of 70%»)]

**Productividad real (METR, 2025)**
- **Estudio:** ensayo aleatorizado de METR, 10-07-2025 (blog; el *preprint* es del 12-7-2025). 16 desarrolladores expertos de código abierto, 246 tareas reales en sus propios repositorios, con Cursor Pro y Claude 3.5/3.7 Sonnet. [E: https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/ ; arXiv:2507.09089] [verificado: arXiv API (Becker, Rush, Barnes y Rein, «Measuring the impact of early-2025 AI on experienced open-source developer productivity»)]
- **Resultado:** con IA tardaron un 19 % más. [verificado: arXiv API]
- **Percepción:** esperaban un 24 % de aceleración, y después seguían creyendo que habían ganado un 20 %. [verificado: arXiv API]
- **Advertencias de METR:** no representa todo el software y es específico de las herramientas de principios de 2025. [en parte verificado: el *abstract* acota el resultado a las herramientas de febrero a junio de 2025; el resto, sin verificar]

**Verifier's law (Jason Wei, julio de 2025)** [sin verificar todo el bloque: jasonwei.net inaccesible]
- **Fuente:** «Asymmetry of verification and verifier's law», https://www.jasonwei.net/blog/asymmetry-of-verification-and-verifiers-law (15–16 de julio de 2025 según fuentes secundarias).
- **La ley**, en paráfrasis: la facilidad de entrenar una IA para resolver una tarea es proporcional a lo verificable que sea la tarea.
- **La asimetría:** muchas tareas son mucho más fáciles de comprobar que de resolver. Cita AlphaEvolve como ejemplo.
- [S: redacción exacta no confirmada]

### Inferences
- **Lo que se devalúa** (inferencia a partir de Wei y del AI Scientist): las contribuciones cuyo ciclo idea → experimento → evaluación cabe entero en un ordenador y tiene métrica automática. Por ejemplo, ganar unos puntos en un benchmark de simulación o variar una arquitectura. Son las que primero puede producir en masa un AI scientist y las que más competencia tendrán.
- **Lo que resiste:**
  - Contribuciones cuya verificación exige el mundo físico: vuelos reales, datos nuevos, validación con estadística.
  - Garantías formales: una demostración es verificable, pero formular el problema y las hipótesis correctas para un sistema real no es trivial. Es un matiz, no un dato.
  - Infraestructura que la comunidad adopta.
- **Consejo práctico para Pablo:** usar estas herramientas para acelerar lo computable (código, barridos de simulación, revisión de literatura) y reservar su ventaja comparativa para lo que no lo es: experimentos reales, datasets abiertos, formulación de problemas, garantías y relación con los usuarios finales. El resultado de METR aconseja medir antes de dar por hecha la ganancia.

### Gaps
- No se encontraron ensayos o estudios de investigadores de robótica de prestigio, verificados, sobre qué contribuciones devalúa la IA. La búsqueda se agotó antes. Pistas [NV]: entradas de blog o charlas de 2025–2026 de investigadores como Chelsea Finn, Ted Xiao o Chris Paxton sobre investigación en la era de los foundation models; no comprobadas.
- *Resuelto*: METR, «Measuring AI ability to complete long tasks» (Kwa et al., arXiv:2503.14499, marzo de 2025; la v4 se titula «… long software tasks»; NeurIPS 2025 según arXiv). El horizonte temporal de las tareas que los modelos de frontera completan con un 50 % de éxito se ha duplicado aproximadamente cada siete meses desde 2019, aunque la tendencia pudo acelerarse en 2024 [verificado: arXiv API; antes NV].
- No se pudo comprobar si hubo un seguimiento de METR en 2026 con herramientas más nuevas.

---

## 5. Consejos de investigadores consolidados para elegir el problema de doctorado

### Takeaway
En esta sesión no se pudo verificar en su fuente ningún consejo clásico sobre cómo elegir el problema (Hamming, Nielsen, Karpathy, Schulman, Guo, Freeman), ni consejos de Scaramuzza o Kumar: la red estaba bloqueada y se agotaron las búsquedas. Sí están verificados los mensajes de investigadores de robótica del §1: Tedrake ve la robótica como agenda de décadas; Goldberg propone que la ingeniería haga útiles a los robots para que recojan datos; Levine recuerda que los sustitutos de los datos reales arrastran las decisiones del diseñador. Todo lo demás va como pista [NV]. *Matiz de la verificación del 6-12-2026*: de esos tres mensajes, solo la idea central de Goldberg está confirmada en una fuente primaria (el resumen de su editorial); los de Tedrake y Levine siguen apoyados en fuentes secundarias o fragmentos.

### Cited Findings
- **Tedrake:** resolver la robótica es una agenda a largo plazo, que puede llevar décadas (*paráfrasis*; antes iba como cita en inglés). [S: https://www.csail.mit.edu/news/mit-roboticists-debate-future-robotics] [sin verificar]
- **Goldberg:** la ingeniería y la ciencia siguen importando porque hacen funcionar a los robots, y así pueden recoger los datos que hacen falta. [S: https://vcresearch.berkeley.edu/news/are-we-truly-verge-humanoid-robot-revolution] [idea coherente con el resumen del editorial, verificado en OpenAlex; la entrevista: sin verificar]
- **Levine:** el comportamiento aprendido en simulación es producto de las decisiones del diseñador del entorno. [E fragmentario: https://sergeylevine.substack.com/p/sporks-of-agi] [sin verificar]
- **Brooks:** las predicciones de tiempos en robótica suelen pecar de optimistas, incluidas las suyas. [S: https://news.yahoo.com/robotics-expert-says-ai-hype-120035508.html] [sin verificar]
- **El curso, a 12-11-2026:** el dinero y los datos están en las empresas; los métodos de evaluación y los datos abiertos, en la academia. Stanford, Berkeley, CMU, MIT y TRI aportan sistemas de recogida baratos (ALOHA, UMI), datasets abiertos (OXE, DROID) y evaluación independiente (RoboArena). Y para una tesis pesa más lo que se puede reproducir (pesos, código, \(n\)) que lo que se anuncia. [C: tema R1a]

### Inferences
- Sin las fuentes clásicas verificadas, la única recomendación con respaldo de esta sesión es estratégica, no de estilo. Hay que situarse donde la academia tiene ventaja comparativa frente a los laboratorios con más recursos: datos abiertos, evaluación independiente, garantías y sistemas reproducibles. Y aceptar horizontes largos.

### Gaps
Pistas para verificar antes de citarlas. Todas son [NV]: ninguna se pudo abrir ni buscar en esta sesión, y las paráfrasis vienen de memoria.
- **Richard Hamming, «You and Your Research»**: charla en Bellcore, 7 de marzo de 1986; transcripción de J. F. Kaiser en https://www.cs.virginia.edu/~robins/YouAndYourResearch.html. *Verificado el 6-12-2026*: el texto existe también como capítulo «You and Your Research» del libro de Hamming *The Art of Doing Science and Engineering* (CRC Press, 1997), pp. 217–223, DOI 10.1201/9781482283198-36 [verificado: Crossref]. La fecha y el lugar de la charla y las ideas que siguen: sin verificar. Ideas que se le atribuyen:
  - Preguntarse cuáles son los problemas importantes del propio campo y trabajar en ellos.
  - Un problema es importante solo si hay un «ataque razonable». Su ejemplo de problemas que no lo son: viajar en el tiempo, la teletransportación y la antigravedad.
  - El conocimiento y la productividad se acumulan como el interés compuesto.
  - Trabajar con la puerta abierta.
  - Reservar tiempo semanal para «grandes pensamientos».
- **Michael Nielsen, «Principles of Effective Research»** (nota técnica, 2004, michaelnielsen.org): distingue a quien resuelve problemas de quien los crea, y defiende tener una visión propia del campo.
- **Andrej Karpathy, «A Survival Guide to a PhD»** (7-09-2016, https://karpathy.github.io/2016/09/07/phd/): elegir terreno fértil, buscar una ventaja propia, ser ambicioso y publicar código. [sin verificar: karpathy.github.io inaccesible el 6-12-2026]
- **John Schulman, «An Opinionated Guide to ML Research»** (2020, joschu.net): investigación guiada por objetivos frente a guiada por ideas. La primera reduce el riesgo de que otro publique antes la misma idea.
- **Philip Guo, *The PhD Grind*** (2012), y **Bill Freeman, «How to do research»** (MIT): no verificados.
- **Davide Scaramuzza y Vijay Kumar:** no se encontraron declaraciones verificables sobre cómo elegir problemas. Sí hay evidencia indirecta de lo que han valorado sus grupos: sistemas reales y hardware o software abiertos (ver §6).

---

## 6. Qué productos de un doctorado han tenido impacto en robótica, con ejemplos aéreos

### Takeaway
En robótica aérea, lo que ha durado y se ha transferido es:
- **Infraestructura abierta:** PIXHAWK y PX4 de la ETH, que acabaron en Auterion; Agilicious; Flightmare; RotorS.
- **Datasets que se convirtieron en referencia:** EuRoC, UZH-FPV, Blackbird.
- **Personas que fundan empresas:** Skydio, de doctorandos del MIT; Zurich-Eye, de la UZH, que pasó a Oculus.

En aprendizaje de robots, el patrón se repite con los datasets abiertos (OXE, DROID) y la evaluación independiente (RoboArena). Un contraejemplo enseña que la herramienta sola no basta: AirSim, de Microsoft, anunció su archivado, y sobrevive en bifurcaciones. Lo que dura es lo que tiene comunidad y mantenimiento.

### Cited Findings
**Infraestructura abierta que salió de la ETH**
- **PIXHAWK:** Meier, L., Tanskanen, P., Heng, L., Lee, G. H., Fraundorfer, F., Pollefeys, M. (2012). «PIXHAWK: A micro aerial vehicle design for autonomous flight using onboard computer vision». *Autonomous Robots* 33(1–2), 21–39, DOI 10.1007/s10514-012-9281-4. [C: temas R1b y M0] [verificado: Crossref]
- **PX4:** Meier, L., Honegger, D., Pollefeys, M. (2015). «PX4: A node-based multithreaded open source robotics framework for deeply embedded platforms». ICRA 2015, 6235–6240, DOI 10.1109/ICRA.2015.7140074. [C] [verificado: Crossref]
- **Auterion:** Lorenz Meier es cofundador y CEO, según la página de la empresa (https://auterion.com). [C: tema R1b, afirmación de la empresa] [no reverificado]
- **PX4 en 2026:** sigue siendo la pila de vuelo de referencia. La v1.17 trae incluso un módulo experimental de control con redes neuronales (mc_nn_control, RAPTOR). [C: temas T1b y A9a, docs.px4.io] [no reverificado]

**Hardware y simuladores de investigación**
- **Agilicious:** Foehn et al. (2022), *Science Robotics* 7(67), eabl6259, DOI 10.1126/scirobotics.abl6259. Cuadricóptero ágil de código y hardware abiertos, de la UZH. [C] [verificado: Crossref]
- **Flightmare:** Song, Naji, Kaufmann, Loquercio y Scaramuzza, CoRL 2020, arXiv:2009.00563. [C: tema M0] [verificado: arXiv API]
- **RotorS:** Furrer, Burri, Achtelik y Siegwart (2016), simulador modular de MAV sobre Gazebo, de la ETH ASL; capítulo en la serie *Studies in Computational Intelligence* (Springer), pp. 595–625, DOI 10.1007/978-3-319-26054-9_23. [C] [verificado: Crossref]
- **Aerial Gym:** Kulkarni, Rehberg y Alexis (2025, RA-L 10(4), 4093–4100, DOI 10.1109/LRA.2025.3548507, arXiv:2503.01471), simulación aérea muy paralelizada. [C] [verificado: arXiv API, Crossref. Añadidos volumen, páginas y DOI]
- **AirSim:** Microsoft anunció en el README que el repositorio «will be archived in the coming year». La continuación es Project AirSim, mantenida por IAMAI (v1.1.0, 24-09-2026). [C: tema B1, consultado en noviembre de 2026] [no reverificado]

**Datasets que se convirtieron en referencia**
- **EuRoC MAV:** Burri et al., IJRR 35(10), 1157–1163, 2016, DOI 10.1177/0278364915620033. Es la base de la comparación de VIO para robots voladores de Delmerico y Scaramuzza (ICRA 2018, pp. 2502–2509, DOI 10.1109/ICRA.2018.8460664). [C] [verificado: Crossref, ambos]
- **UZH-FPV:** Delmerico et al., ICRA 2019, DOI 10.1109/ICRA.2019.8793887. [C] [verificado: Crossref]
- **Blackbird:** Antonini et al., IJRR 2020, DOI 10.1177/0278364920908331. [C] [verificado: Crossref]

**Ecosistema Crazyflie**
- El firmware de Bitcraze se usa como plataforma de investigación. En 2026 seguían saliendo trabajos de modelado del Crazyflie Brushless: Gräfe, Scherer, Hönig y Trimpe, «How to model your Crazyflie Brushless», arXiv:2603.05944. [C: temas A1 y A2] [verificado: arXiv API]

**Spin-offs** [C: tema R1b] [no reverificado]
- **Skydio:** sus fundadores se conocieron como doctorandos en el MIT, donde trabajaban en drones autónomos, y ayudaron a crear Project Wing antes de fundar la empresa en 2014. Lo que se transfirió fue gente. (Afirmación de la empresa.)
- **Zurich-Eye:** fundada en septiembre de 2015 por tres antiguos miembros del grupo de Scaramuzza; pasó a Oculus VR Zúrich (Facebook) en 2016. Fuente: noticia de la UZH-RPG del 14-09-2016.

**Lo que no se ha transferido**
- El curso no encontró ningún producto que diga usar una política aprendida de extremo a extremo como Swift o MonoRace. DJI y Skydio publican percepción, estimación y planificación por separado. [C: tema R1b, observación del curso]

**Competiciones como banco de prueba real**
- **MonoRace** (Bahnam et al., TU Delft, arXiv:2601.15222): ganó la A2RL de 2025 con una sola cámara. [C] [verificado: arXiv API (cámara monocular de obturador rodante más IMU; ganó la competición A2RL de 2025)]
- **Reto de vuelo autónomo de SPRIN-D:** la CTU de Praga ganó con navegación sin GNSS a escala de kilómetros (Werner et al., arXiv:2510.01348). [C: tema R1b] [verificado: arXiv API (título «… A Winning System from the SPRIN-D Challenge»; vuelos de 9 km por debajo de 25 m sin GNSS). La afiliación a la CTU se mantiene por C]

**Aprendizaje de robots en general**
- OXE y DROID como datos abiertos; RoboArena como evaluación independiente que la industria ya usa como argumento (GR00T N2). [C: tema R1a] [OXE y DROID verificados (Crossref); lo de GR00T N2: sin verificar]

### Inferences
- **Lo que comparten los productos duraderos:**
  - Resolvían una necesidad de infraestructura de la comunidad: autopiloto, simulador, dataset, protocolo de evaluación.
  - Eran abiertos.
  - Salieron de grupos con práctica de experimentos reales.
  - Siguen siendo útiles cuando cambian los algoritmos de moda: PX4 sigue y hoy aloja redes neuronales; EuRoC se usa con métodos aprendidos.
- **Por qué resisten a la IA general:** un modelo mejor no sustituye un dataset real nuevo ni una plataforma que la gente usa. Al contrario, los necesita. Es una inferencia.
- **El caso AirSim** recuerda que publicar no basta: hace falta comunidad, mantenimiento o una institución detrás.

### Gaps
- **[NV]:** que PX4 naciera concretamente del doctorado de Meier en la ETH (fecha de inicio del proyecto, 2008–2009, y fecha de la tesis) no se verificó. Lo verificado es que PIXHAWK (2012) y PX4 (2015) son papers de la ETH firmados por Meier, y que Meier cofundó Auterion.
- **[NV]:** el origen de Bitcraze y del Crazyflie (proyecto de aficionados hacia 2009) y Crazyswarm (Preiss et al., ICRA 2017) no se verificaron.
- No hay métricas de adopción verificadas (citas, descargas, número de usuarios) para decir que EuRoC o PX4 son «estándar». Es una inferencia razonable, sin cifra.

---

## 7. Criterios explícitos para elegir un objetivo de investigación «duradero», con su fuente

### Takeaway
Un objetivo de doctorado resiste el progreso de la IA general si cumple cuatro condiciones, y mejor cuantas más:
- **Su cuello de botella es físico, regulatorio o de evidencia**, no de capacidad de modelo: datos reales de dron, cómputo y latencia a bordo, certificación, validación con estadística.
- **Se apoya en los métodos que escalan**, en vez de competir con ellos (*bitter lesson*).
- **Deja un producto que la comunidad reutiliza**: dataset, plataforma, protocolo o garantía.
- **Su evaluación exige el mundo real** y no cabe en un bucle automático.

Para la tesis de Pablo (belief states y world models en drones con observabilidad parcial), las combinaciones con más respaldo son tres: belief calibrado bajo restricciones de cómputo a bordo, garantías o *assurance* de world models y políticas aprendidas, y datos y benchmarks reales y abiertos de vuelo con observabilidad parcial.

### Cited Findings
Cada criterio, con la evidencia que lo respalda. Las fuentes están detalladas en los §1–6. (Marcas actualizadas el 6-12-2026.)

1. **Usar métodos que escalen con datos y cómputo, no estructura hecha a mano que un modelo mayor aprenderá solo.** La estructura incorporada ayuda a corto plazo y se estanca a largo. Contrapeso: el coste total (energía, cómputo, datos) cuenta, y la estructura humana (convolución, invariancias) ha sido decisiva. Debate de ICRA 2025: harán falta datos y modelos. [Sutton 2019, paráfrasis sin verificar; Brooks 2019, sin verificar; Science Robotics eaea7897: referencia verificada en Crossref, posiciones S]
2. **Que el cuello de botella sea el dato físico, que no se compra con cómputo.** DROID necesitó 18 laboratorios durante 12 meses para 350 h. Goldberg habla de la «data gap» de 100.000 años. En drones, los datasets VLA son escasos y sobre todo simulados, y CrossFormer no tenía datos de cuadricóptero. Tener acceso a datos que otros no tienen, o generarlos de forma eficiente, es defendible. [DROID, verificado (arXiv HTML, Crossref); Goldberg, título verificado (Crossref), explicación S; AIR-VLA y AirNav, verificado (arXiv HTML); CrossFormer, C y arXiv API]
3. **Que respete restricciones físicas que no se relajan al escalar:** latencia de bucle cerrado, memoria, energía. π0 gasta 46 ms de prellenado frente a un paso de 20 ms; un Jetson Orin NX tiene 8 o 16 GB; la latencia de percepción limita la velocidad segura; el coste energético es el argumento de Brooks. [C: A12a, A12b, B4; π0 46 ms verificado (arXiv HTML); Falanga et al. verificado (Crossref); Brooks 2019, sin verificar]
4. **Que conecte con garantías y certificación, donde el ritmo lo marcan instituciones y evidencia.** Las barreras de la NRC de 2014 (V&V, sistemas adaptativos) siguen. EASA solo tiene guía para ML de niveles 1 y 2. La NPA 2025-07 deja RL e IA generativa para después. El nivel 3 sigue en exploración en 2026. La FAA separa IA «learned» y «learning». [NRC 2014, referencia verificada (Crossref), contenido sin verificar; EASA, E sin reverificar; FAA, E/S sin reverificar]
5. **Que la verificación del resultado exija el mundo real.** Lo fácil de verificar es lo primero que la IA aprende, y los AI scientists de 2026 solo trabajan en informática. Las contribuciones que se juzgan con vuelos reales, ensayos con \(n\) suficiente o una prueba formal son menos automatizables. [Wei 2025, S sin verificar; Lu et al., *Nature* 2026, verificado (Crossref, OpenAlex), salvo el «solo informática» de UBC, sin verificar; RoboArena, C y arXiv API]
6. **Que deje un producto reutilizable y abierto, con plan de mantenimiento.** Ejemplos: PX4 → Auterion; Agilicious; Flightmare; EuRoC y UZH-FPV; OXE, DROID y RoboArena. Contraejemplo: AirSim archivado. [C: R1a, R1b, B1, M0; referencias bibliográficas verificadas en Crossref y arXiv API]
7. **Que sea complementario de los foundation models, no rival.** Los VLA de 2025–2026 piensan en tierra a 4–10 Hz y ninguno lleva belief ni corre a bordo. Gemini Robotics 1.5 ya separa un planificador (ER) de un VLA. Una tesis que aporte la pieza a bordo (estimación del belief, world model compacto, filtro de seguridad) gana valor cuando los modelos grandes mejoran, en vez de perderlo. [C: A12b; Gemini Robotics 1.5, verificado (arXiv API)]
8. **Que tenga horizonte largo y metas intermedias publicables.** La robótica es una agenda de décadas (Tedrake). Las predicciones de plazos suelen ser optimistas (Brooks). Conviene un objetivo que siga abierto en 2030, con hitos de 6–12 meses. [CSAIL, S sin verificar; scorecard de Brooks 2026, S sin verificar]
9. **Que tenga un uso social claro y un camino regulatorio identificable**, para que el sistema pueda llegar a usarse: SORA 2.5 y U-space en Europa, Part 108 en EE. UU. [C: R1b]. La parte de utilidad y diversión es subjetiva y no tiene fuente; la cubren otros investigadores (aplicaciones).

### Inferences
**Prueba rápida de durabilidad**, una pregunta por criterio. Es una síntesis de este trabajo, no la regla de ningún autor.
- (a) Si en 2028 sale un modelo diez veces mayor, ¿mi contribución sobra o vale más?
- (b) ¿Se puede verificar mi resultado sin hardware ni datos reales? Si la respuesta es sí, un AI scientist puede competir.
- (c) ¿Dejo algo que otros usarán: datos, código, plataforma, protocolo o garantía?
- (d) ¿Choca mi problema con una restricción física o regulatoria que no depende del tamaño del modelo?
- (e) ¿Tengo acceso privilegiado a algo: datos, laboratorio, colaboración con un operador o el regulador?

**Aplicado a la tesis de Pablo** (inferencias para que el redactor las contraste con las notas de world models y retos aéreos):
- **(i) Belief y world models compactos que corren a bordo con latencia acotada e incertidumbre calibrada.** Cumple los criterios 1, 3, 5 y 7.
- **(ii) Assurance de componentes aprendidos con observabilidad parcial:** filtros de seguridad sobre el belief, monitores de fuera de distribución, evidencia para la *learning assurance* de EASA. Cumple los criterios 4, 5 y 8.
- **(iii) Un dataset o benchmark real y abierto de vuelo con observabilidad parcial.** Se recogería con hardware-in-the-loop o en colaboración, sabiendo que el curso no vuela drones y que la recogida real dependería de socios o datasets públicos. Cumple los criterios 2, 5 y 6.
- **Riesgo de (iii):** un dataset exige acceso a vuelo real, y las reglas del curso dicen que Pablo no vuela. La vía realista sería colaborar con un grupo que vuele o reutilizar datasets públicos con anotación nueva.

**Lo que conviene evitar:** una tesis cuyo núcleo sea mejorar unos puntos un benchmark de simulación con una variante de arquitectura. Choca con los criterios 1 y 5 a la vez.

### Gaps
- Faltan consejos verificados de investigadores consolidados (§5) que respalden con autoridad los criterios 6 y 8. Hay que verificarlos antes de usarlos.
- No se encontró ningún estudio empírico (bibliométrico o de trayectorias) que relacione el tipo de producto de un doctorado en robótica con su impacto posterior. Los ejemplos del §6 son anecdóticos, aunque estén verificados.
- **Para completar estas notas** hay que permitir en la red al menos incompleteideas.net, rodneybrooks.com, science.org, arxiv.org, easa.europa.eu, karpathy.github.io, cs.virginia.edu, michaelnielsen.org y jasonwei.net, y reponer el cupo de búsquedas. *Actualizado el 6-12-2026*: arxiv.org ya es accesible (API y HTML); los demás siguen bloqueados, además de sakana.ai, metr.org, faa.gov, csail.mit.edu, en.wikipedia.org y substack.

## Registro de verificación (2026-12-06)

**Cómo se comprobó.** Con un agente de usuario genérico y sin datos personales se consultaron la API de arXiv (metadatos, fechas de versión, comentarios, *journal_ref*, *abstract*), el texto HTML de arXiv (DROID, π0, AIR-VLA, AirNav, VLN-AR, RTC), Crossref (todos los DOI citados más los nuevos que se encontraron), OpenAlex (resúmenes del editorial de Goldberg, del debate, de Swift y del artículo de *Nature* del AI Scientist; sedes; reseñas de *Mind Children*; el capítulo de Hamming) y Semantic Scholar (limitado por el límite de peticiones). Se intentó abrir incompleteideas.net, la copia de cs.utexas.edu, rodneybrooks.com, cs.virginia.edu, jasonwei.net, karpathy.github.io, sakana.ai, metr.org, easa.europa.eu y Wikipedia: ninguno respondió desde la sesión. También se buscó en los *abstracts* de arXiv y en OpenAlex alguna reproducción literal de la frase de Sutton, sin resultado.

**Correcciones.**
- DROID: se añaden RSS 2024 con DOI y el detalle 18 laboratorios / 13 instituciones / 50 personas. Se señala que el *abstract* de arXiv dice 84 tareas y el texto, 86.
- π0: las 10.000 h, las 7 configuraciones y las 68 tareas pasan de fuente secundaria a verificadas en el artículo; se añade RSS 2025.
- Gemini Robotics 1.5: el 25-09-2025 es la fecha del blog; el arXiv es del 2-10-2025.
- Nature (AI Scientist): se añaden número 8107, páginas 914–919 y fecha en línea del 25-3-2026. La tasa del 70 % pasa a verificada. «Revisor comparable al humano» y «la calidad escala» quedan sin verificar, porque no están en el resumen.
- METR (*Long Tasks*): se añaden autor principal, arXiv:2503.14499 y NeurIPS 2025, y la v4 cambia el título; pasa de NV a verificado.
- Datos y referencias completados: páginas y volúmenes de EuRoC, UZH-FPV, Blackbird, Falanga et al., Wabersich et al., Dawson et al., PIXHAWK, Delmerico y Scaramuzza, RotorS y Bauersfeld y Scaramuzza; DOI de Bansal et al. (CDC 2017).

**Preprints que ya están publicados.** VLN-AR, arXiv:2611.23930 (*IEEE T-RO* 2026, DOI 10.1109/TRO.2026.3754505); «UAVs Meet LLMs» (*Information Fusion* 122, 103158, 2025, DOI 10.1016/j.inffus.2025.103158); Aerial Gym (RA-L 10(4), 2025, DOI 10.1109/LRA.2025.3548507); CognitiveDrone (IROS 2026); Open X-Embodiment (ICRA 2024, con DOI).

**Citas literales pasadas a paráfrasis marcada**, porque no se pudo confirmar su redacción exacta en ninguna fuente accesible: las dos de Sutton (apertura y observaciones 1–2), la de Moravec tomada de Wikipedia, «pure fantasy thinking», «held up pretty well», «a little too optimistic» y «What is easy for humans…» de Brooks (vía prensa), «Solving robotics is a long-term agenda» de Tedrake (vía nota del MIT), la frase de la NRC y «a small amount of data in the real world» de Swift.

**Citas que se mantienen literales.**
- Verificadas: «substantial investments in hardware and human labour» (DROID); «data scarcity» y «absence of benchmarks» (AIR-VLA); «differ drastically from UAV-centric views» (VLN-AR).
- Sin verificar, pero se dejan como literales porque citan documentos técnicos y no autores: la del README de AirSim y «10k+ hours» del README de openpi.

**Verificados (resumen).** Referencias de arXiv: los 21 identificadores citados existen y coinciden en título y autores (arXiv API). DOI: se citan 26; 25 se comprobaron en Crossref y uno (la reseña de *Robotica*) en OpenAlex, y todos existen y corresponden al título citado. Cifras confirmadas en la fuente: DROID, OXE, π0, METR, AI Scientist (70 %), CrossFormer (900K, 20 robots), RTC (más de 300 ms) y π0 (46 ms).

**Sin verificar (resumen).** Todo lo que depende de ensayos personales y webs:
- Sutton, Brooks (las tres entradas), Levine (blog y podcast), Wei y la nota del MIT.
- EASA (Roadmap, Concept Papers 2 y 3, NPA 2025-07), FAA y las dos hojas de ruta.
- Sakana: nota de 6,33, nombre del workshop y retirada. UBC.
- Gemini Robotics 2 y GR00T N2 en RoboArena (afirmaciones de empresa).
- La sede CoRL 2025 de RoboArena, la página de la empresa de π0 con 8 robots y las 3.800 h de OXE.
- La explicación de Goldberg de los 100.000 años, sus ejemplos (taxis, paquetes, Ambi Robotics) y la keynote y moderación del debate.
- Moravec pp. 15–16.
- Hamming: fecha y lugar de la charla e ideas. Nielsen, Karpathy, Schulman, Guo y Freeman.
- Sutton y Silver (2025).
- Regulación UE/EE. UU. y TII, que se mantienen por C.

**Referencias que no existen o son erróneas.** No se encontró ninguna referencia inexistente. La única etiqueta incorrecta fue la fecha de Gemini Robotics 1.5 atribuida al arXiv, y no se eliminó ningún dato por falso. El título de METR *Long Tasks* era correcto para la v1 de marzo de 2025; la v4 lo cambió.
