# Aplicaciones de drones con impacto social cuyo cuello de botella es la autonomía bajo incertidumbre (estado a diciembre de 2026)

> **Nota de método (léela antes de usar estas notas).** En esta sesión `WebFetch` no podía abrir ninguna página: fallaron por red research.jku.at, arxiv.org, export.arxiv.org, api.crossref.org, miteco.gob.es, pubmed.ncbi.nlm.nih.gov, climate.copernicus.eu y eldebate.com. Además, el presupuesto de búsquedas compartido (200 por turno) se agotó después de unas 37 búsquedas mías. Por eso **cada cifra de estas notas se ha comprobado solo en el extracto que el buscador devuelve de la página citada, no leyendo el texto completo**. Las cifras son coherentes entre fuentes salvo donde se indica, pero antes de publicarlas conviene abrir la fuente primaria (sobre todo el avance anual 2025 del MITECO, el balance de la Xunta y los resultados oficiales de XPRIZE Wildfire). Lo que no pude confirmar está en «Gaps», nunca en «Cited Findings». Las cifras que solo publica una empresa se dan como afirmaciones suyas.

## 1. Búsqueda y rescate (SAR): montaña y bosque, avalanchas, mar y edificios derrumbados

### Takeaway
Los equipos SAR ya usan drones a diario para búsquedas rápidas (*hasty search*) con cámara visible y térmica. Lo que sigue fallando no es volar, sino **encontrar a la persona**: el dosel oculta el suelo, la térmica da muchos falsos positivos, revisar las imágenes cansa a los operadores, la batería es corta y la cobertura de comunicaciones es pobre. El mejor resultado de investigación (búsqueda autónoma bajo dosel con *airborne optical sectioning*, Science Robotics 2021) encontró a 38 de 42 personas escondidas, pero no hay estudios de campo grandes con tasas de detección o tiempos hasta el hallazgo comparables.

### Cited Findings
**Bosque y montaña: uso real y límites**
- Murphy y Manzini describen la búsqueda rápida aérea (*aerial hasty search*) como una búsqueda en vídeo FPV de las zonas de mucha visibilidad: carreteras, gasoductos, vías de tren, servidumbres de tendido eléctrico, campos abiertos y masas de agua. — [Manzini y Murphy, arXiv 2309.01904 (2023)](https://arxiv.org/abs/2309.01904)
- El mismo trabajo señala que un dosel denso hace «casi imposible» ver el suelo. Cita un caso de estudio en el que se pensó en usar drones pero no se emplearon en la búsqueda inicial por la baja probabilidad de éxito bajo dosel denso. — [arXiv 2309.01904](https://ar5iv.labs.arxiv.org/html/2309.01904)
- Estudio de campo de DJI y EENA (Irlanda y Gales, 2018): los drones encuentran a la persona más rápido que los equipos de tierra, pero los protocolos importan mucho, y los equipos pedían más información sobre la persona desaparecida para guiar los vuelos. El extracto no incluía las cifras de detección. — [EENA, Drone Efficacy Study](https://eena.org/wp-content/uploads/Drone-Efficacy-Study-1.pdf); [AOPA (2018)](https://www.aopa.org/news-and-media/all-news/2018/october/01/drone-study-reveals-potential-and-limits)
- Un piloto de bomberos enumera los problemas que se repiten en AOPA: muchos falsos positivos generados por el dron, una gestión difícil de la batería, condiciones duras para las personas e incidentes desorganizados. — [AOPA (2018)](https://www.aopa.org/news-and-media/all-news/2018/october/01/drone-study-reveals-potential-and-limits)
- Prueba piloto en la bahía de Morecambe (Reino Unido): un detector automático dio muchos falsos positivos y falsos negativos, con una tasa de verdaderos positivos «insuficiente para aplicaciones críticas para la seguridad». — [LJMU Research Online, SAR_Published.pdf](https://researchonline.ljmu.ac.uk/id/eprint/11583/1/SAR_Published.pdf)
- La térmica funciona mejor al amanecer y al anochecer, cuando hay más contraste. Los animales producen falsos positivos térmicos, y la interpretación manual de las imágenes es «extremadamente tediosa» y lleva a fatiga y a identificaciones erróneas. — fuentes agregadas por el buscador: [LJMU](https://researchonline.ljmu.ac.uk/id/eprint/11583/1/SAR_Published.pdf), [Manzini y Murphy](https://ar5iv.labs.arxiv.org/html/2309.01904)
- La mayoría de los equipos de Mountain Rescue England & Wales que operan drones forman a sus pilotos al nivel del certificado general VLOS (*General VLOS Certificate*). Es decir, vuelan dentro del alcance visual, no BVLOS. — [RICS Land Journal](https://ww3.rics.org/uk/en/journals/land-journal/drone-use-mountain-rescue.html)
- Nueva Gales del Sur (Australia), 2026: un sistema de IA analiza en tiempo real el vídeo del dron, asigna a cada objeto una probabilidad de ser una persona y avisa al piloto, que se acerca y confirma con la cámara térmica. Es una noticia, no un estudio. — [DroneXL, 22 jul 2026](https://dronexl.co/2026/07/22/nsw-ai-drone-rescue-kosciuszko-hikers/)

**Investigación: ver a través del dosel (*airborne optical sectioning*, AOS)**
- Schedl, Kurmi y Bimber, «An autonomous drone for search and rescue in forests using airborne optical sectioning», *Science Robotics* 6(55), artículo eabg1188, 2021. En 17 experimentos de campo, con varios tipos de bosque y condiciones de vuelo, el dron encontró a 38 de 42 personas escondidas. Con rutas predefinidas encontró 30 de 34 casos, con una precisión media (*average precision*) del 86 %. Con muestreo adaptativo, que vuelve a comprobar cada detección, encontró a las 8 personas, con una precisión media del 100 %. — [FH OÖ Pure](https://pure.fh-ooe.at/en/publications/an-autonomous-drone-for-search-and-rescue-in-forests-using-airbor/); [arXiv 2105.04328](https://arxiv.org/abs/2105.04328); [AAAS](https://www.aaas.org/news/rescue-drone-sees-through-thick-forest-track-people)
- En ese sistema, el procesado de imagen, la clasificación y la adaptación de la ruta se hacen a bordo y en tiempo real. Solo se envían al equipo los resultados de clasificación, así que funciona con enlaces intermitentes de muy poco ancho de banda. AOS integra muchas imágenes térmicas tomadas a lo largo de la ruta para «rebanar ópticamente» la oclusión del follaje. Muestrear en una sola dimensión reduce el tiempo de vuelo y reduce a una décima parte la complejidad de las imágenes respecto a métodos anteriores. — [arXiv 2105.04328](https://arxiv.org/abs/2105.04328v1)
- Este grupo de la JKU de Linz tiene trabajos previos y posteriores: «Search and Rescue with Airborne Optical Sectioning» (arXiv 2009.08835, 2020), un artículo de Kurmi et al. en *Scientific Reports* (2022) que combina clasificación de personas con AOS, y un *preprint* de 2026 (arXiv 2605.15326) que fusiona visible e infrarrojo con AOS y YOLOv5. Del preprint solo verifiqué el título y el tema. — [arXiv 2009.08835](https://arxiv.org/pdf/2009.08835); [arXiv 2605.15326](https://arxiv.org/html/2605.15326)
- Según la nota de la JKU, el grupo ha seguido desarrollando un dron «totalmente autónomo» que encuentra a personas desaparecidas en bosques. — [JKU news](https://www.jku.at/en/news-events/news/detail/news/weiterentwicklung-vollautonome-drohne-kann-vermisste-menschen-in-waeldern-finden)
- Un *preprint* de 2026 propone localizar a excursionistas desde un dron a partir de su señal Wi-Fi («Take Me Home, Wi-Fi Drone»). Solo verifiqué el título. — [arXiv 2604.09115](https://arxiv.org/pdf/2604.09115)

**Avalanchas (detección del transceptor ARVA)**
- Politecnico di Torino (Silvagni et al., *Geomatics, Natural Hazards and Risk*, 2017): un cuadricóptero comercial modificado, con receptor de baliza de avalancha, que despega, aterriza y ejecuta misiones de forma totalmente autónoma. Los autores señalan como problemas abiertos la interferencia, la meteorología adversa y la falta de un marco regulatorio completo en muchos países. — [preprint TGNH-2015-0193](https://iris.polito.it/retrieve/handle/11583/2652945/127446/TGNH-2015-0193%20-%20Multipurpose%20UAV%20for%20Search%20and%20Rescue%20Operations%20in%20Mountain%20Avalanche%20Events-PREPRINT.pdf)
- Universidad de Bolonia: una ley de control *extremum seeking* sin modelo lleva al dron con ARVA cerca de la víctima («UAV-Based Search and Rescue in Avalanches using ARVA: An Extremum Seeking Approach»), y observadores robustos estiman la posición de la víctima (*postprint* en IEEE TCST). — [arXiv 2106.14514](https://arxiv.org/abs/2106.14514v1); [postprint IEEE TCST](https://cris.unibo.it/retrieve/9737e80d-ed1d-49bc-9f43-5820b08c70a8/IEEE_TCST_PostPrint.pdf)
- «Sky Savers» (2025): Powder-Bee, un VTOL eléctrico de 600 g que vuela patrones de búsqueda prefijados y aterriza al detectar la señal. Los autores advierten de que la interferencia electromagnética del propio dron perjudica la recepción del transceptor. Otro diseño citado allí (Atlas AVALANCHE PRO) cuelga el transceptor 1–2 m por debajo del dron. — [SciTePress 2025](https://www.scitepress.org/PublishedPapers/2025/137364)

**Mar (persona en el agua, *man overboard*)**
- La OMS estima unas 300 000 muertes por ahogamiento al año (datos de 2021). La tasa ha bajado un 38 % desde 2000 (de 6,1 a 3,8 por cada 100 000 habitantes), y 9 de cada 10 muertes ocurren en países de renta baja y media. — [OMS, nota de 13‑12‑2024](https://www.who.int/news/item/13-12-2024-drowning-deaths-decline-globally-but-the-most-vulnerable-remain-at-risk); [OMS, Global status report on drowning prevention 2024](https://www.who.int/publications/i/item/9789240103962)
- SeaDronesSee (Varga et al., WACV 2022) es un *benchmark* para detectar personas en mar abierto desde UAV: más de 54 000 fotogramas y 400 000 instancias anotadas, tomados entre 5 y 260 m de altitud, con servidor de evaluación. — [WACV 2022 (CVF)](https://openaccess.thecvf.com/content/WACV2022/papers/Varga_SeaDronesSee_A_Maritime_Benchmark_for_Detecting_Humans_in_Open_Water_WACV_2022_paper.pdf)
- MOBDrone tiene más de 125 000 imágenes de dron en entorno marino, con varias altitudes, ángulos e iluminaciones, pensadas para detectar personas caídas al agua. — [Papers with Code](https://astro.paperswithcode.com/paper/mobdrone-a-drone-video-dataset-for-man)
- El proyecto europeo SARA desarrolló un sistema de drones capaz de detectar embarcaciones que necesitan rescate a unas 12 millas náuticas. — [CORDIS](https://www.cordis.europa.eu/article/id/428504-drone-plays-lookout-for-sea-rescue/es)
- Los servicios de drones (RPAS) de la Agencia Europea de Seguridad Marítima (EMSA) para Salvamento Marítimo se detallan en la sección 3.

**Edificios derrumbados (terremoto de Turquía y Siria, 2023)**
- Los drones se usaron sobre todo para cartografía y evaluación de daños, más que para localizar supervivientes. Las imágenes de satélite y de dron sirvieron para decidir dónde buscar primero. — [Universidad de Twente](https://www.utwente.nl/en/news/2024/1/1313372/resilience-reflections-22-sky-guardians)
- Las primeras 12 horas a dos días son críticas, y los equipos internacionales pueden tardar 24–48 h en llegar. — [NPR, 16‑02‑2023](https://www.npr.org/2023/02/16/1156636019/the-earthquake-in-turkey-and-syria-offers-lessons-and-reminders-for-disaster-res)
- Un investigador de Twente lo resume así: «desarrollamos soluciones, pero no se usan en la práctica». — [U‑Today](https://www.utoday.nl/news/72511/post-disaster-help-we-developed-solutions-but-they-are-not-used-in-practice)
- BRINC, fabricante de drones, afirma haber hecho unos 50 vuelos, sobre todo de reconocimiento de edificios inseguros e identificación de restos. Es una afirmación de la empresa. — [BRINC](https://brincdrones.com/?p=3784)
- El PNUD usó drones de parafoil para seguir los escombros y cita la autonomía de vuelo como límite de los drones convencionales en zonas grandes. — [PNUD Türkiye](https://www.undp.org/turkiye/blog/revolutionizing-debris-tracking-using-parafoil-drones-turkiyes-earthquake-aftermath)

### Inferences
- El cuello de botella en SAR es **decidir dónde mirar y cuándo creerse una detección**, no la plataforma. El estado del objetivo (dónde está la persona y si está viva) es oculto. Las observaciones son ruidosas y sesgadas, con muchos falsos positivos térmicos y falsos negativos bajo dosel. Además, la «visibilidad» depende de la acción, porque el punto de vista decide cuánta oclusión se atraviesa. Es un POMDP de búsqueda con percepción activa casi de manual.
- El muestreo adaptativo de Schedl et al., que vuelve a comprobar las detecciones, subió la precisión del 86 % al 100 %. Es una evidencia empírica de que **decidir activamente cómo confirmar una detección** compensa. Es la forma más simple de actuar sobre un *belief*, y la tesis puede generalizarla: elegir punto de vista, altitud y sensor para reducir la incertidumbre.
- Que los equipos pidan información del perfil de la persona desaparecida (EENA) indica que la ***prior* del *belief*** (modelos de comportamiento de personas perdidas) es una entrada operativa real, no un detalle académico.
- La combinación de comunicaciones intermitentes (AOS envía solo detecciones), poca batería y pilotos VLOS pide **autonomía a bordo con cómputo limitado**, que es uno de los hilos del curso.
- En edificios derrumbados la brecha es de adopción y de autonomía en interiores sin GNSS. El problema práctico documentado en Turquía fue cartografiar rápido y priorizar dónde buscar, más que encontrar personas con el dron.

### Gaps
- No encontré tasas de detección ni tiempos hasta el hallazgo agregados para operaciones reales. Las cifras del estudio DJI/EENA de 2018 y del ensayo aleatorizado turco en montaña nevada ([PubMed 28928001](https://pubmed.ncbi.nlm.nih.gov/28928001/), con el tiempo hasta el primer contacto como variable principal) no aparecieron en los extractos.
- Un resumen de búsqueda mencionaba un estudio con víctima simulada en el que el equipo con dron encontró a la persona «unos 3 minutos antes», y un caso de 2021 en el que la detección llegó tras 4 h 31 min de análisis. No pude atribuir ninguno de los dos con seguridad a su fuente, así que no los cito.
- No verifiqué la revista ni la paginación de «Search and Rescue with Airborne Optical Sectioning». Un enlace de Springer Nature con DOI 10.1038/s42256-020-00261-3 apareció junto a él en los resultados, probablemente su versión en *Nature Machine Intelligence* (2020), pero no comprobé que sean el mismo trabajo.
- Sin cifras verificadas sobre rescates en montaña en España (GREIM de la Guardia Civil, servicios autonómicos), ni sobre el número anual de víctimas de avalanchas en Europa.
- Sin cifras verificadas de muertes de migrantes en rutas marítimas (OIM, ruta atlántica hacia Canarias): se agotó el presupuesto de búsquedas.
- La afirmación de DJI de que sus drones han ayudado a rescatar a cierto número de personas no se buscó. Si se usa, debe presentarse como afirmación de la empresa.
- Otras referencias que habría que añadir y que no comprobé en esta sesión: el trabajo de R. Murphy/CRASAR sobre robots en desastres y el *DARPA Subterranean Challenge* (como antecedente).

## 2. Incendios forestales: detección temprana, cartografía, apoyo a la extinción y operaciones nocturnas (lente Europa, España y Galicia)

### Takeaway
2025 fue la peor temporada registrada en la UE, con más de un millón de hectáreas según EFFIS. España tuvo su peor año desde 1994, y Galicia el mayor incendio de su historia (Larouco, Ourense). A la vez, XPRIZE Wildfire (finales en junio de 2026) ha llevado la frontera hacia sistemas autónomos que detectan **y** atacan un incendio en menos de 10 minutos. En la investigación, la vigilancia de incendios ya se formula como POMDP con *belief maps*.

### Cited Findings
**Magnitud del problema**
- UE 2025: la página de situación del JRC da 1 034 552 ha quemadas. La nota del JRC y la EEA del 31‑03‑2026 da 1 079 538 ha en casi 8 000 incendios de 25 de los 27 Estados miembros, la peor temporada registrada. Sumando todos los territorios que analiza EFFIS (incluidos países europeos fuera de la UE, Oriente Medio y el norte de África) se quemaron 2 242 195 ha. El récord anterior de la UE era de 988 524 ha (2017). La diferencia entre 1 034 552 y 1 079 538 ha no se explica en los extractos. — [JRC, situación actual](https://joint-research-centre.ec.europa.eu/projects-and-activities/natural-and-man-made-hazards/fires/current-wildfire-situation-europe_en); [JRC, 31‑03‑2026](https://joint-research-centre.ec.europa.eu/jrc-news-and-updates/2025-was-eus-most-destructive-wildfire-season-record-2026-03-31_en); [EEA Climate‑ADAPT](https://climate-adapt.eea.europa.eu/en/news-archive/2025-was-eus-most-destructive-wildfire-season-on-record)
- EFFIS solo cartografía incendios de más de 30 ha, que suman alrededor del 95 % de la superficie que arde cada año en la UE. — [Science Media Centre España](https://sciencemediacentre.es/en/wildfires-2025-burned-more-one-million-hectares-across-european-union-nearly-half-area-located)
- España 2025 según EFFIS: unas 380 000 ha a mediados de agosto, la peor temporada desde 1994 (cuando ardieron 437 602 ha, según el Ministerio). — [Euronews, 21‑08‑2025](https://www.euronews.com/green/2025/08/21/spains-sees-worst-wildfire-season-since-1994-with-382000-hectares-burned-so-far-in-2025)
- Un artículo revisado por pares que usa datos de EFFIS da 392 183 ha en España y 278 121 ha en Portugal: 670 304 ha en la península ibérica en 2025. (la revista, por el prefijo s42408, sería *Fire Ecology*, sin comprobar) — [Springer, 2026, s42408-026-00465-9](https://link.springer.com/article/10.1186/s42408-026-00465-9)
- Cifras oficiales del MITECO (superficie forestal): el avance al 31‑10‑2025 da 347 534,22 ha aportadas por las comunidades autónomas y 349 984,22 ha con la estimación del Ministerio. Existe un avance anual del 01‑01 al 31‑12‑2025, pero no pude leer su cifra final. — [MITECO, avance 31‑10‑2025](https://www.miteco.gob.es/content/dam/miteco/es/biodiversidad/temas/incendios-forestales/Avance%20informativo%2031%20de%20octubre%202025.pdf); [MITECO, avance anual 2025](https://www.miteco.gob.es/content/dam/miteco/es/biodiversidad/temas/incendios-forestales/Avance_IIFF_2025_.pdf)
- 2026 también va mal: el MITECO situó la superficie forestal afectada en 254 730 ha en agosto de 2026, frente a 295 580 ha en la misma fecha de 2025. — [MITECO, nota de agosto de 2026](https://www.miteco.gob.es/es/prensa/ultimas-noticias/2026/agosto/la-superficie-forestal-afectada-por-incendios-se-situa-en-254-73.html)
- Galicia 2025, balance de la Xunta presentado en noviembre de 2025 por la conselleira do Medio Rural: 118 966 ha quemadas y 1 492 incendios. El 70 % fueron provocados, 673 (45 %) se produjeron en agosto, y el 67 % de la superficie era monte raso frente a un 33 % arbolado. — [El Debate, 04‑11‑2025, citando a la Xunta](https://www.eldebate.com/espana/galicia/20251104/xunta-cifra-casi-119000-hectareas-quemadas-2025-70-incendios-fueron-provocados_351546_amp.html)
- **Conflicto de cifras en Galicia:** EFFIS (cartografía por satélite) eleva la superficie quemada en Galicia a algo más de 171 000 ha desde el inicio del verano, frente a las 118 966 ha de la Xunta. — [El Salto](https://www.elsaltodiario.com/galicia/crisis-incendios-forestales-galicia-se-acerca-fin-163-000-hectareas-arrasadas); [eldiario.es](https://www.eldiario.es/1_bf8124)
- **Conflicto sobre el incendio de Larouco / A Rúa (Ourense):** Euronews, con datos de EFFIS, le atribuye 44 424 ha y lo llama el mayor incendio de la historia de Galicia y el mayor de España en lo que va de siglo. La Xunta habla de unas 30 000 ha. — [Euronews](https://www.euronews.com/green/2025/08/21/spains-sees-worst-wildfire-season-since-1994-with-382000-hectares-burned-so-far-in-2025); [El Debate / Xunta](https://www.eldebate.com/espana/galicia/20251104/xunta-cifra-casi-119000-hectareas-quemadas-2025-70-incendios-fueron-provocados_351546_amp.html)
- La Xunta anunció un aumento del 50 % de la inversión en prevención de incendios para 2026. — [Xunta, nota 018338](https://www.xunta.gal/notas-de-prensa/-/nova/018338/medio-rural-incrementa-50-investimento-para-2026-prevencion-contra-incendios)

**Frontera tecnológica: XPRIZE Wildfire (2026)**
- XPRIZE Wildfire es un concurso de cuatro años dotado con 11 M$. En el Track B (*Autonomous Wildfire Response*), los equipos debían detectar y extinguir un incendio de alto riesgo en 10 minutos o menos dentro de una zona grande y ambientalmente compleja. Las pruebas finales duraron dos semanas en junio de 2026 cerca de Nenana (Alaska). — [Sheffield](https://sheffield.ac.uk/eee/news/university-sheffield-team-achieves-3rd-place-and-500000-xprize-wildfire-competition); [XPRIZE, finales del Track B](https://annualreport.xprize.org/news/finals-testing-autonomous-wildfire-response); [IEEE Spectrum](https://spectrum.ieee.org/wildfire-drones)
- Los premios se entregaron el 23‑09‑2026 en Nueva York (New York City Fire Museum), 4,55 M$ en total. Del Track B, 3,5 M$ se repartieron entre tres finalistas. Del Track A (detección desde el espacio), 1,05 M$ entre cinco equipos, con el primer premio (500 000 $) para SIRIUS Wildfire Alliance. — [PG&E / PR Newswire](https://www.pge.com/en/newsroom/currents/future-of-energy/xprize-wildfire-awards-4m-to-innovators-advancing-wildfire-detection-and-response.html); [Placera (nota de prensa)](https://www.placera.se/pressmeddelanden/pacific-gas-electric-xprize-wildfire-awards-4-55m-to-innovators-advancing-wildfire-detection-and-response-20260923)
- El equipo AURA (Universidad de Sheffield, Universidad de Bristol y Fire Foresight) quedó tercero en el Track B, con 500 000 $, y dice haber logrado detección autónoma y persistente dentro del umbral de 10 minutos. Lo afirma la propia universidad. — [Sheffield](https://sheffield.ac.uk/eee/news/university-sheffield-team-achieves-3rd-place-and-500000-xprize-wildfire-competition); [Bristol](https://www.bristol.ac.uk/news/2026/september/bristol-robotics-team.html)
- Dryad Networks dice haber recibido 800 000 $ por su resultado en las finales del Track B. Es una afirmación de la empresa. — [Business Wire](https://secure.businesswire.com/news/home/20260923024178/en/Dryad-Wins-International-XPRIZE-Wildfire-Award-for-Autonomous-Wildfire-Detection-and-Suppression)
- El equipo DeepFire de la LSU recibió un reconocimiento especial de 100 000 $. — [LSU](https://www.lsu.edu/mediacenter/news/2026/09/23_deepfire_award.php)

**Investigación con formulación POMDP / *belief***
- Julian y Kochenderfer, «Distributed Wildfire Surveillance with Autonomous Aircraft Using Deep Reinforcement Learning» (arXiv 1810.04244, publicado en 2019). Modelan la vigilancia del incendio como un **POMDP**, porque el controlador solo ve parte del estado. Comparan dos controladores descentralizados entrenados con DRL: uno con las observaciones inmediatas de cada avión y otro con un mapa compartido del estado del fuego más la historia de lugares visitados. Ambos siguen la expansión del fuego mejor que un controlador *receding horizon* en línea y escalan a distinto número de aviones y formas de incendio. — [arXiv 1810.04244](https://arxiv.org/pdf/1810.04244); [Scilit](https://www.scilit.net/publications/235289f57f88dd66010c7448b2881fae)
- Un trabajo complementario, «Image-based Guidance of Autonomous Aircraft for Wildfire Surveillance and Prediction», construye *belief maps* a partir de imágenes y entrena sobre ellos un controlador DRL. — [arXiv 1810.02455](https://arxiv.org/pdf/1810.02455)
- Otros trabajos recientes (solo verifiqué título y tema):
  - «PyroTrack: Belief-Based Deep Reinforcement Learning Path Planning for Aerial Wildfire Monitoring in Partially Observable Environments» (2024). — [arXiv 2403.11095](https://arxiv.org/pdf/2403.11095)
  - «Hierarchical Framework for Optimizing Wildfire Surveillance and Suppression using Human-Autonomous Teaming» (2024, con Kochenderfer). — [arXiv 2406.17189](https://arxiv.org/html/2406.17189v1)
  - «FIRE-VLM: A Vision-Language-Driven Reinforcement Learning Framework for UAV Wildfire Tracking in a Physics-Grounded Fire Digital Twin» (2026). — [arXiv 2601.03449](https://arxiv.org/pdf/2601.03449)
  - «An Information-Collecting Drone Management Problem for Wildfire Mitigation». — [arXiv 2301.07013](https://arxiv.org/pdf/2301.07013)

### Inferences
- Los incendios son quizá el dominio que mejor encaja con *world models* + *belief states*. El estado relevante (frente activo, focos secundarios, intensidad) está oculto por el humo y se ve a trozos. La dinámica es estocástica y depende del viento, el combustible y la topografía, que es justo lo que modela un *world model*. Hay que coordinar varios vehículos (Dec-POMDP) y decidir entre vigilar y extinguir bajo incertidumbre. El paso de vigilar a detectar y atacar en menos de 10 minutos que exige XPRIZE convierte el problema en control en bucle cerrado con latencia.
- Galicia aporta un caso de estudio propio: muchos incendios simultáneos (673 solo en agosto de 2025), alta proporción de incendios provocados (70 %, según la Xunta), dos tercios de la superficie en monte raso y discrepancias de hasta unas 50 000 ha entre la Xunta y EFFIS. Esto último indica que **la propia estimación del estado del incendio es incierta** incluso a posteriori.
- La noche, el humo y el viento son exactamente los factores que degradan la observación. Una política que razona sobre un *belief* (¿dónde está el frente que ya no veo?) en lugar de reaccionar a la última imagen es la apuesta natural.

### Gaps
- No pude leer la cifra anual definitiva de 2025 del MITECO ni el desglose oficial por comunidades autónomas. Las cifras de Galicia proceden de prensa que cita a la Xunta, no del documento de la Xunta.
- No identifiqué al ganador del primer puesto del Track B de XPRIZE Wildfire ni el reparto exacto de los 3,5 M$. Hay que comprobarlo en xprize.org/wildfire.
- No encontré (se agotó el presupuesto) datos verificados sobre el uso operativo de drones en el dispositivo gallego (Xunta/Seaga) o estatal (UME, BRIF) durante 2025, ni sobre vuelos nocturnos.
- Sin cifras verificadas de víctimas mortales de los incendios de 2025 en España.

## 3. Ámbito marítimo: persona al agua, vigilancia costera, vertidos, pesca ilegal y acuicultura (lente Galicia)

### Takeaway
La vigilancia marítima con RPAS ya es un servicio europeo consolidado (EMSA desde 2014, con despliegues para Salvamento Marítimo frente a Galicia). Galicia concentra casi toda la mitilicultura española y tiene un servicio autonómico de guardacostas que ya ha incorporado drones contra el marisqueo furtivo. Lo que falta es autonomía para **buscar** objetivos pequeños, móviles y a la deriva en un mar con reflejos, oleaje y mala visibilidad.

### Cited Findings
- La EMSA empezó a explorar los RPAS para vigilancia marítima en 2014. El servicio se ofrece gratis a las autoridades de los Estados miembros con funciones de guardacostas y a las agencias de la UE. — [EMSA FAQ](https://emsa.europa.eu/faq-rpas/item/4296-why-rpas-for-maritime-surveillance.html); [EMSA](https://www.emsa.europa.eu/we-do/digitalisation/maritime-monitoring/items.html?id=4474)
- En febrero de 2019 empezaron en España los vuelos RPAS de la EMSA en apoyo de SASEMAR (Salvamento Marítimo) en búsqueda y rescate y en vigilancia de la contaminación. — [EMSA, noticia 3452](https://www.emsa.europa.eu/newsroom/latest-news/item/3452-rpas-spain.html)
- La EMSA publicó una nota titulada «Spanish authorities deploy EMSA's remotely piloted aircraft to enhance general maritime surveillance off the coast of Galicia». No pude leer su fecha ni su contenido. — [EMSA, nota de prensa 4474](https://www.emsa.europa.eu/newsroom/press-releases/item/4474-spanish-authorities-deploy-emsa%25E2%2580%2599s-remotely-piloted-aircraft-to-enhance-general-maritime-surveillance-off-the-coast-of-galicia.html)
- En julio de 2025 la EMSA tenía nueve operaciones RPAS en paralelo, y había RPAS en espera a bordo de 11 de sus buques fletados para responder a vertidos. — [EMSA, noticia 5531](https://emsa.europa.eu/newsroom/latest-news/item/5531-nine-operations-in-parallel-for-emsa’s-rpas-service.html)
- El informe «EMSA RPAS services for maritime surveillance 2017–2023» concluye que los RPAS son ya un servicio central de la EMSA y que varias autoridades de guardacostas han desplegado después sus propias operaciones RPAS. — [EMSA, informe 5276](https://www.emsa.europa.eu/publications/reports/item/5276-emsa-rpas-services-for-maritime-surveillance-2017-2023.html)
- Mejillón gallego, según la Xunta:
  - En 2025 la acuicultura marina gallega produjo 189 251 t, de las que 177 638 t fueron mejillón.
  - En 2024 se rondaron las 179 000 t, con un valor de más de 128 M€.
  - Hay alrededor de 3 300 bateas en las rías.
  - El extracto no me permitió distinguir cuál de las dos notas de prensa da cada cifra. — [Xunta, nota 025129](https://www.xunta.gal/notas-de-prensa/-/nova/025129/villaverde-destaca-liderado-galicia-acuicultura-nacional-compromiso-xunta-sector); [Xunta, nota 025489](https://www.xunta.gal/notas-de-prensa/-/nova/025489/villaverde-apoia-sector-miticultor-busca-alternativas-para-garantir-subministro)
- Un informe de Mercasa (2026) dice que Galicia produjo el 97 % del mejillón de acuicultura de España. — [Mercasa, acuicultura.pdf](https://www.mercasa.es/wp-content/uploads/2026/02/acuicultura.pdf)
- Las cifras de posición europea y mundial son antiguas o no tienen fecha:
  - Un artículo de 2005 sitúa a Galicia como segundo productor mundial de mejillón, tras China, y primero de Europa. — [Dialnet](https://dialnet.unirioja.es/descarga/articulo/1991817.pdf)
  - La OCU atribuye a Galicia el 40 % de la producción europea y el 15 % de la mundial, sin año claro. — [OCU](https://www.ocu.org/alimentacion/carnes-pescados/noticias/mejillon)
  - En 2021, según la Xunta, se rondaron las 251 000 t, de modo que la producción ha bajado desde entonces. — [Xunta, hemeroteca 125878](https://www.xunta.gal/hemeroteca/-/nova/125878/galicia-garante-venda-consumo-seguro-arredor-250-000-toneladas-mexillon-con-10)
- Servizo de Gardacostas de Galicia:
  - En septiembre de 2021 incorporó ocho drones (cuatro aéreos y cuatro submarinos), dentro de un plan de renovación de flota de más de 12 M€. — [Xunta, hemeroteca 140672](https://www.xunta.gal/es/hemeroteca/-/nova/140672/labor-xunta-lucha-contra-furtivismo-permitio-incautar-mas-26-500-utiles-2021)
  - En 2025 hizo 9 726 inspecciones, levantó 2 568 actas de infracción y realizó 36 785 incautaciones contra el furtivismo. Es un dato de la Xunta, y el extracto no permitió fijar cuál de sus notas lo da. — [Xunta, nota 020358](https://www.xunta.gal/notas-de-prensa/-/nova/020358/villaverde-remarca-que-galicia-unica-comunidade-espana-cun-servizo-gardacostas); [Xunta, nota 027073](https://www.xunta.gal/notas-de-prensa/-/nova/027073/unidade-policia-nacional-adscrita-gardacostas-galicia-comisan-mais-112-quilos)
- La unidad de drones de la Policía Local de Vigo (Unidad Fénix) vigila el marisqueo ilegal y ha interceptado a furtivos en playas de Vigo, en coordinación con Gardacostas y la cofradía. — [Vigoé](https://www.vigoe.es/?p=529349)
- Los datos de detección de personas en el mar (SeaDronesSee, MOBDrone) y de ahogamientos (OMS) están en la sección 1.

### Inferences
- Una persona en el agua es un objetivo **pequeño, móvil y a la deriva**. El *belief* sobre su posición se expande con el tiempo según corrientes y viento, y la detección empeora con los reflejos y el oleaje. Es la versión dinámica del problema de búsqueda de la sección 1, y pide propagar el *belief* con un modelo de deriva (un *world model* físico o aprendido) más percepción activa.
- La vigilancia de pesca ilegal y furtivismo es un problema de **información incompleta y adversaria**: el furtivo se esconde y reacciona a la presencia del dron. Encaja con POMDP y con juegos de búsqueda y evasión. Los datos de inspecciones de Gardacostas dan la escala del problema en Galicia.
- En las bateas, la observación a escala de ría (calidad del agua, bloom de microalgas, estado de las bateas) es más un problema de monitorización y muestreo adaptativo que de vida o muerte. Su valor social es económico y ambiental.

### Gaps
- No verifiqué el número actual de RPAS, las bases ni las operaciones de Salvamento Marítimo en 2025–2026, ni el contenido de la nota de la EMSA sobre Galicia.
- No verifiqué cifras de vertidos ni la detección de pesca ilegal (IUU) con drones.
- No verifiqué ninguna referencia sobre la detección con drones de mareas rojas o biotoxinas (los cierres de polígonos de bateas) en las rías gallegas.
- No verifiqué ninguna referencia de modelos de deriva para SAR marítimo (por ejemplo, el software de planificación SAR de la guardia costera estadounidense).

## 4. Logística médica y humanitaria: sangre, vacunas y desfibriladores

### Takeaway
Es el dominio más maduro operativamente: Zipline afirma superar los 2,5 millones de entregas comerciales en 2026, y hay estudios revisados por pares en Ruanda y Suecia con efectos medibles. Lo que queda abierto es sobre todo regulatorio y de operaciones (BVLOS, meteorología, aterrizaje o entrega en sitios desconocidos), y encaja **menos** con una tesis sobre *belief states*, salvo en la fase final de entrega en entornos no estructurados.

### Cited Findings
- Schierbeck et al., *The Lancet Digital Health* (diciembre de 2023), estudio prospectivo observacional entre abril de 2021 y mayo de 2022 en el oeste de Suecia. En los 55 casos con ambos tiempos registrados, el dron llegó antes que la ambulancia en 37 (67 %), con una ventaja mediana de 3 min 14 s. De las 18 paradas cardiacas reales, el desfibrilador llevado por el dron se usó en 6, y 2 tenían ritmo desfibrilable. Una persona sobrevivió, según el Karolinska Institutet. — [PDF del artículo (VGR)](https://www.vgregion.se/contentassets/74ed4a24d73c4f648bcc87aa22721539/schierbeck-et-al-the-lancet-dh-aed-drones-231123.pdf); [Karolinska Institutet](https://news.ki.se/drones-enabled-the-use-of-defibrillators-before-ambulance-arrival)
- El proyecto lo llevan el Karolinska Institutet, la Region Västra Götaland, SOS Alarm y Everdrone, y se prueba desde 2020. En Suecia se producen unas 6 000 paradas cardiacas extrahospitalarias al año, y sobrevive alrededor de una de cada diez. — [Karolinska Institutet](https://news.ki.se/drones-enabled-the-use-of-defibrillators-before-ambulance-arrival)
- Piloto previo (Gotemburgo y Kungälv, 2020; *European Heart Journal*, 2022): el desfibrilador se entregó en 11 de 12 envíos (92 %), y el dron llegó antes que la ambulancia en el 64 % de los casos. — [PubMed 34438449](https://pubmed.ncbi.nlm.nih.gov/34438449/)
- Zipline en Ruanda (Nisingizwe et al., *The Lancet Global Health*, 2022): más de 12 000 entregas en dos años. La sangre llegó en promedio 79 minutos antes que por carretera, y la caducidad de unidades de sangre, plaquetas y plasma bajó dos tercios (67 %) en los primeros 12 meses. El estudio no evaluó el coste. — [UBC](https://www.med.ubc.ca/?p=59893); [Baillie Gifford (resumen del artículo)](https://view.ceros.com/baillie-gifford/2-pioneers-of-decarbonisation-zipline)
- Otro estudio, de Wharton en *Manufacturing & Service Operations Management*, estimó una reducción del 40 % del desperdicio. Un *working paper* de Wharton que cita Zipline habla de hasta un 51 % menos de mortalidad materna intrahospitalaria. Esta última cifra es una afirmación difundida por la empresa a partir de un trabajo no revisado. — [Wharton Knowledge](https://knowledge.wharton.upenn.edu/article/how-rwanda-is-using-drones-to-improve-health-care/); [Zipline](https://www.zipline.com/blog/journal-article-last-mile-delivery-reduces-maternal-mortality-by-51)
- Afirmaciones de Zipline:
  - Enero de 2026: más de 2 millones de entregas comerciales, más de 600 M$ captados y una valoración de 7 600 M$. — [Zipline, enero de 2026](https://www.zipline.com/newsroom/zipline-surpasses-2-million-deliveries-raises-more-than-600m-to-power-next-phase-of-growth-and-expands-operations-to-houston-and-phoenix)
  - Julio de 2026: más de 2,5 millones de entregas, más de 135 millones de millas autónomas comerciales y 20 millones de artículos entregados «sin un incidente de seguridad». — [Zipline, julio de 2026](https://www.zipline.com/newsroom/zipline-accelerates-u-s-growth-with-13x-marketplace-expansion-new-leadership-hires-and-launches-in-austin-and-cleveland)
- Uber y Zipline se marcan como objetivo un millón de entregas al día en 2029. Es una afirmación de las empresas. — [eWEEK](https://www.eweek.com/news/uber-zipline-drone-delivery/)

### Inferences
- La logística médica ha resuelto la autonomía «en ruta» con rutas conocidas, infraestructura propia y entrega por paracaídas o cabrestante. Lo que la limita es la regulación BVLOS, el tiempo meteorológico y la integración con los servicios de emergencia. Para una tesis de *belief states*, el ángulo defendible es la **entrega en el último metro en sitios no preparados**: elegir un punto de suelta o aterrizaje seguro con observación parcial y riesgo para las personas que hay cerca. También la entrega de desfibriladores, donde cada segundo cuenta y el destino no se conoce con precisión.
- Los resultados suecos muestran que la ventaja en tiempo existe (67 % de llegadas antes que la ambulancia), pero que el desfibrilador se usó en pocos casos (6 de 18). El cuello de botella está tanto en la interacción con quien lo recibe como en el vuelo.

### Gaps
- No verifiqué el estado de la regla BVLOS de la FAA (Part 108) ni del U-space europeo en diciembre de 2026, porque se agotó el presupuesto de búsquedas.
- Sin estudios de 2024–2026 más recientes sobre entrega de desfibriladores por dron (Irlanda, Países Bajos, EE. UU.).
- Sin cifras de la OMS o de EuReCa sobre paradas cardiacas extrahospitalarias en Europa.
- No verifiqué el título exacto ni el DOI del artículo de Nisingizwe et al.

## 5. Medio ambiente y conservación (y agricultura, de pasada)

### Takeaway
El caso de referencia es XPRIZE Rainforest (2024): explorar 100 ha de selva en 24 h con drones que despliegan sensores en el dosel. Es un problema de **recogida de información con presupuesto limitado** bajo oclusión extrema. La cobertura de censos de fauna, antifurtivismo, glaciares y plásticos quedó incompleta.

### Cited Findings
- XPRIZE Rainforest, finales de 2024 en Amazonas (Brasil): los equipos tenían 24 h para explorar 100 ha (1 km²) de selva y 48 h para entregar resultados. Ganó Limelight Rainforest (antes Team Waponi), que se llevó 5 M$ de una bolsa de 10 M$. Su sistema usa un dron para dejar caer una plataforma de muestreo en el dosel, que recoge datos bioacústicos, imágenes e insectos, y clasifica especies con *machine learning*. En la final identificó más de 250 especies y unos 700 taxones. Quedó segundo Map of Life Rapid Assessments. — [XPRIZE](https://www.xprize.org/news/xprize-rainforest-names-limelight-rainforest-winner-of-biodiversity-tech-competition); [Mongabay](https://news.mongabay.com/2024/11/five-year-rainforest-tech-competition-culminates-with-four-winners/); [NJIT](https://news.njit.edu/njit-biologist-among-10m-xprize-competition-winners-rainforest-biodiversity-sampling-tech)

### Inferences
- En conservación, la autonomía bajo incertidumbre aparece como **muestreo adaptativo**: decidir dónde colocar sensores o adónde volar para maximizar las especies detectadas en un tiempo dado. Es *information gathering* con *belief* sobre la distribución de especies, y está menos ligado a salvar vidas de forma inmediata.
- El antifurtivismo de fauna comparte la estructura adversaria de la pesca ilegal (sección 3).

### Gaps
- No pude verificar, porque se agotó el presupuesto, referencias clave como Hodgson et al. 2018 sobre censos con drones más precisos que con observadores humanos (*Methods in Ecology and Evolution*; no comprobado en esta sesión), el uso de drones contra la caza furtiva (Air Shepherd y similares), el seguimiento de glaciares y hielo, los plásticos en el océano o la salud de los bosques.
- Sin cifras verificadas sobre agricultura. El temario la deja en segundo plano.

## 6. Inspección de infraestructuras y evaluación de daños tras desastres (contraste)

### Takeaway
La cartografía y la evaluación de daños tras un desastre es donde los drones se usan con más éxito (Turquía 2023). Es un problema **mayormente estructurado**: la zona es conocida, la cobertura se planifica y se procesa después del vuelo. Por eso sirve de contraste con los dominios críticos para la vida, donde lo difícil es la decisión bajo incertidumbre.

### Cited Findings
- En el terremoto de 2023 en Turquía, los datos de dron se procesaron en minutos para producir ortomosaicos, según Pix4D (afirmación de la empresa). La cartografía fue el uso más claro, y las imágenes se usaron para priorizar dónde buscar. — [Pix4D](https://pix4d.com/blog/swift-action-importance-drones-disaster-response); [Universidad de Twente](https://www.utwente.nl/en/news/2024/1/1313372/resilience-reflections-22-sky-guardians)
- El PNUD usó drones de parafoil para seguir los escombros y señala la autonomía limitada de los drones convencionales en zonas grandes. — [PNUD Türkiye](https://www.undp.org/turkiye/blog/revolutionizing-debris-tracking-using-parafoil-drones-turkiyes-earthquake-aftermath)
- Hay un artículo de 2024 en *Bulletin of Earthquake Engineering* sobre el terremoto, pero no verifiqué ni su título ni su contenido. — [Springer, s10518-024-01867-3](https://link.springer.com/10.1007/s10518-024-01867-3)

### Inferences
- La inspección tiene incertidumbre (defectos ocultos, viento cerca de estructuras), pero su objetivo suele estar quieto y su geometría es conocida. Para una tesis sobre *belief states*, solo interesa la inspección **activa**, en la que el dron decide dónde mirar para confirmar un daño, o la inspección en interiores sin GNSS.

### Gaps
- Sin datos verificados sobre el uso de drones en la DANA de Valencia (2024) ni en otras catástrofes españolas recientes.

## 7. Desminado humanitario y detección de minas (solo uso civil)

### Takeaway
El problema es enorme. Ucrania tiene unos 139 000 km² potencialmente contaminados según UNMAS, y en el mundo hubo al menos 6 929 víctimas de minas y restos explosivos en 2025. Los drones ya se usan en el **reconocimiento no técnico** (fotografía aérea más IA), con ganancias de productividad grandes según ONG. La detección de objetos enterrados y la decisión de dónde inspeccionar siguen siendo problemas abiertos de observabilidad parcial.

### Cited Findings
- Contaminación en Ucrania (estimaciones que varían según la fuente y la fecha):
  - UNMAS: más del 20 % del territorio, unos 139 000 km². — [UN Geneva, junio de 2025](https://www.ungeneva.org/en/news-media/news/2025/06/107106/it-elephant-ukraines-unexploded-mine-problem); [UN News](https://news.un.org/en/story/2025/06/1164121)
  - Demine Ukraine: más de 132 000 km².
  - Otros expertos: más de 142 000 km² potencialmente peligrosos. — [RBC-Ukraine](https://newsukraine.rbc.ua/news/almost-150-000-square-kilometres-of-danger-1764750434.html)
- Desde la invasión a gran escala se han declarado seguros unos 35 000 km². — [Yahoo News](https://www.yahoo.com/news/35-000-sq-km-ukrainian-155326273.html)
- Un estudio de campo de 2025 de Norwegian People's Aid analizó con IA imágenes de drones comerciales y aumentó un 800 % la productividad del reconocimiento. La IA está entrenada para detectar amenazas explosivas pequeñas que el ojo humano puede pasar por alto. Es imagen óptica, no magnetometría, y la cifra procede de una ONG y se publicó en prensa. — [Euromaidan Press, 04‑11‑2025](https://euromaidanpress.com/2025/11/04/ai-drones-boost-ukraine-demining-surveys-800-percent/)
- Una fuente del sector afirma que un dron puede inspeccionar hasta 50 ha al día. El Gobierno ucraniano planeaba para 2025 inspecciones técnicas de 31 000 km² con drones y sistemas robóticos. — [Ukrainska Pravda](https://www.pravda.com.ua/eng/news/2025/06/14/7517105); [Kyiv Independent](https://kyivindependent.com/nobot/ai-powered-drone-company-to-assist-in-demining-ukrainian-farmlands)
- Landmine Monitor 2025 (datos de 2024): al menos 6 279 víctimas de minas y restos explosivos de guerra (1 945 muertos y 4 325 heridos). El 90 % de las víctimas de estatus conocido eran civiles (5 385), y Myanmar fue el país con más víctimas (2 029). — [Landmine Monitor 2025, Major Findings](https://the-monitor.org/api/assets/reports/Landmine-Monitors/LMM2025/Downloads/LM2025-Major-Findings_EN.pdf); [HRW, 01‑12‑2025](https://www.hrw.org/news/2025/12/01/landmines-action-needed-to-reinforce-ban)
- Landmine Monitor 2026 (datos de 2025): al menos 6 929 víctimas, un 10 % más que en 2024 y el máximo de cinco años. El 84 % eran civiles, y la mitad de las víctimas civiles de edad conocida eran niños. — [UN News, diciembre de 2026](https://news.un.org/en/story/2025/12/1166476); [Al Jazeera, 24‑11‑2026](https://aljazeera.com/news/2026/11/24/global-landmine-casualties-hit-a-five-year-high-driven-by-myanmar-syria); [HRW, 24‑11‑2026](https://hrw.org/news/2026/11/24/landmines-new-use-production-undermine-ban-treaty)
- Hay un informe de Mine Action Review sobre Ucrania (2026), pero no pude leerlo. — [Clearing the Cluster Munition Remnants 2026 – Ukraine](https://www.mineactionreview.org/assets/downloads/Clearing_CMR_2026_Ukraine.pdf)

### Inferences
- El desminado desde el aire es un problema de **búsqueda de objetivos ocultos y estáticos** con sensores imperfectos (vegetación, objetos enterrados o pequeños), con un coste asimétrico enorme del falso negativo. Encaja con planificación consciente del riesgo sobre un *belief* espacial: dónde volar y con qué sensor para reducir la incertidumbre en las parcelas que importan, como las tierras de cultivo.
- El contexto ucraniano es bélico. La tesis debe quedarse en el desminado humanitario (reconocimiento y liberación de tierras) y usar *datasets* públicos o sintéticos.

### Gaps
- No encontré fuentes sobre drones con magnetómetro o con radar de penetración en el suelo (GPR) en el desminado humanitario de Ucrania, ni evaluaciones revisadas por pares del estudio de NPA.
- Sin cifras verificadas de víctimas de minas en Ucrania.
- La nota de UN News citada para 2026 tiene una URL con «2025/12», posiblemente de la edición de 2025 del informe. Hay que confirmar a qué edición corresponde.

## 8. Problemas de decisión transversales con observabilidad parcial y trabajos que los formulan como POMDP

### Takeaway
En todos los dominios aparece el mismo núcleo: **un estado oculto** (dónde está la persona, el frente del fuego, la mina o el furtivo), **observaciones ruidosas y dependientes de la acción** (oclusión, humo, reflejos, falsos positivos térmicos), **recursos limitados** (batería, enlace, cómputo a bordo, piloto VLOS) y **coste asimétrico del error**. Ya existen formulaciones POMDP explícitas para la búsqueda de personas (Sandino et al. 2021; Shrinking POMCP 2024) y para incendios (Julian y Kochenderfer 2019; PyroTrack 2024). Lo que falta es llevarlas a campo a escala real, con *world models* aprendidos y con incertidumbre calibrada.

### Cited Findings
- Sandino, Maire, Caccetta, Sanderson y González, «Drone-Based Autonomous Motion Planning System for Outdoor Environments under Object Detection Uncertainty», *Remote Sensing* 13(21):4481 (noviembre de 2021). Caso de estudio SAR: un cuadricóptero de menos de 2 kg busca a una persona perdida en monte bajo australiano (*bushland*). La navegación se modela como POMDP y se resuelve en vuelo y en tiempo real con *augmented belief trees* (ABT) y el *toolkit* TAPIR. Una versión en arXiv (2308.10671) describe vuelos reales con imágenes en color y térmicas. — [DOAJ](https://doaj.org/article/b6b6c48f97534b51aaf2127e17f5355f); [PDF del autor](https://conradsanderson.id.au/pdfs/sandino_motion_planning_remote_sensing_2021.pdf); [arXiv 2308.10671](https://www.arxiv.org/pdf/2308.10671)
- «Shrinking POMCP: A Framework for Real-Time UAV Search and Rescue» (arXiv 2411.12967, noviembre de 2024). Formula la planificación de rutas SAR como POMDP y propone una variante de POMCP para respetar restricciones de tiempo real. En AirSim (3D) la integra con un *world model* probabilístico para mantener el *belief* y con un navegador neurosimbólico para evitar obstáculos, y obtiene tiempos de búsqueda bastante menores que los métodos alternativos. — [arXiv 2411.12967](https://arxiv.org/abs/2411.12967); [PDF, U. Szeged](https://www.math.u-szeged.hu/~mmaroti/pdf/2024%20Shrinking%20POMCP%20a%20framework%20for%20real-time%20UAV%20search%20and%20rescue.pdf)
- «Proactive Intention Recognition for Joint Human-Robot Search and Rescue Missions through Monte-Carlo Planning in POMDP Environments» (2019). — [arXiv 1908.10125](https://arxiv.org/pdf/1908.10125)
- Un trabajo de 2018 propone un espacio de estados relativo para la búsqueda con UAV, en el que el vehículo no sigue la posición absoluta del objetivo sino solo su posición relativa. — [arXiv 1801.01228](https://arxiv.org/pdf/1801.01228v1.pdf)
- Incendios: Julian y Kochenderfer (POMDP y DRL descentralizado con mapas de *belief*) y PyroTrack (DRL basado en *belief*), detallados en la sección 2. — [arXiv 1810.04244](https://arxiv.org/pdf/1810.04244); [arXiv 2403.11095](https://arxiv.org/pdf/2403.11095)
- Avalanchas: los enfoques publicados usan *extremum seeking* sin modelo y observadores robustos, no POMDP (sección 1). — [arXiv 2106.14514](https://arxiv.org/abs/2106.14514v1)
- Percepción activa bajo oclusión: el muestreo adaptativo de AOS, con doble comprobación de detecciones, sube la precisión media del 86 % al 100 % en campo (sección 1). — [arXiv 2105.04328](https://arxiv.org/abs/2105.04328)

### Inferences
**Mapa de problemas de decisión por dominio** (síntesis de las secciones 1–7; las valoraciones de encaje son inferencias mías):

| Dominio | Estado oculto | Por qué la observación es parcial | Problema de decisión POMDP | Encaje con *belief states* + *world models* | Enlace con Galicia |
|---|---|---|---|---|---|
| SAR en bosque y montaña | posición y estado de la persona | dosel, falsos positivos térmicos, contraste según la hora | búsqueda probabilística + percepción activa (punto de vista, altitud, confirmar o no) | **muy alto** (ya hay POMDP con vuelos reales) | montes gallegos y Ancares |
| SAR marítimo | posición de una persona a la deriva | reflejos, oleaje, objetivo diminuto, noche | búsqueda con *belief* que se difunde (modelo de deriva = *world model*) | **muy alto** | Salvamento Marítimo, Costa da Morte |
| Avalanchas | posición de la víctima enterrada | señal ARVA ruidosa, interferencia del propio dron | localización de fuente con incertidumbre | alto, en un nicho estrecho | escaso |
| Incendios | frente activo, focos, intensidad | humo, noche, campo de visión limitado | vigilancia y seguimiento multiagente (Dec-POMDP); asignación vigilar/extinguir | **muy alto** (dinámica que aprender) | 2025 récord; Ourense |
| Furtivismo y pesca ilegal | presencia y posición del infractor | ocultación adversaria | búsqueda y evasión, POMDP adversario | medio-alto | Gardacostas, rías |
| Desminado | posición de las minas | vegetación, objetos enterrados o pequeños | búsqueda estática consciente del riesgo; elección de sensor | alto (FN muy costoso) | no |
| Logística médica | punto de entrega seguro, meteorología | sitio desconocido, personas alrededor | aterrizaje o suelta con riesgo | medio (último metro) | dispersión rural gallega (inferencia) |
| Conservación | distribución de especies | dosel, fauna críptica | muestreo adaptativo con presupuesto | medio | rías y monte |
| Inspección y daños | defectos y daños | geometría conocida; incertidumbre menor | cobertura planificada | bajo (contraste) | — |

- Hay un patrón que se repite: **los conjuntos de datos y detectores existen (SeaDronesSee, MOBDrone, AOS), pero la capa de decisión que los usa está mucho menos validada en campo**. Los POMDP de SAR de 2021 y 2024 usan entornos pequeños o simulación (AirSim). Ese hueco entre percepción y decisión es el sitio natural para la tesis.
- Los cuatro hilos del curso aparecen como limitaciones reales en las fuentes. Comunicaciones mínimas (AOS) y piloto VLOS piden autonomía a bordo. Falsos positivos y dosel son observabilidad parcial. Las brechas de adopción («soluciones que no se usan en la práctica») son sim-to-real. Y el procesado a bordo en tiempo real es cómputo limitado.
- Para un objetivo plurianual, los candidatos más fuertes por impacto, encaje y lente gallega son: (1) la búsqueda de personas en bosque o mar con *belief* explícito y percepción activa, y (2) la vigilancia de incendios con un *world model* de propagación y *belief* sobre el frente. Ambos tienen formulaciones POMDP publicadas que sirven de línea base y competiciones o *datasets* públicos con los que evaluar.

### Gaps
- No encontré, por presupuesto, trabajos de 2025–2026 que formulen como POMDP el SAR marítimo, el desminado o el antifurtivismo con drones, ni revisiones recientes (2024–2026) de *active perception* para UAV en SAR.
- No verifiqué en esta sesión trabajos clásicos que habría que añadir como antecedente, como la planificación de rutas para búsqueda en monte de Lin y Goodrich o los modelos de comportamiento de personas perdidas de Koester. Están **sin verificar** y no deben citarse sin comprobarlos.
- La investigación debería continuar con acceso de red a arxiv.org, miteco.gob.es, xunta.gal, pubmed y xprize.org para abrir las fuentes primarias y completar estos huecos.
