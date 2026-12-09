# Referencias usadas en el código

Búsqueda hecha el 9 de diciembre de 2026 en PubMed, Consensus y la web. Cada fuente dice
dónde se usa.

## Contexto clínico (Centruroides)

- Skolnik AB, Ewald MB. Pediatric scorpion envenomation in the United States: morbidity,
  mortality, and therapeutic innovations. *Pediatr Emerg Care* 2013;29(1):98-103.
  [doi:10.1097/PEC.0b013e31827b5733](https://doi.org/10.1097/PEC.0b013e31827b5733)
- Boyer LV et al. Antivenom for critically ill children with neurotoxicity from scorpion
  stings. *N Engl J Med* 2009;360(20):2090-8.
  [doi:10.1056/NEJMoa0808455](https://doi.org/10.1056/NEJMoa0808455) — el síndrome
  neuromotor se resuelve en horas con antiveneno: justifica medir cambios en el tiempo.
- Kang AM, Brooks DE. Geographic distribution of scorpion exposures in the United States,
  2010-2015. *Am J Public Health* 2017;107(12):1958-63.
  [doi:10.2105/AJPH.2017.304094](https://doi.org/10.2105/AJPH.2017.304094) — fasciculaciones
  y nistagmo como signos propios de *C. sculpturatus*.
- Mohammed S et al. Neurotoxic effects of scorpion envenomation, a video of nystagmus,
  dysmetria, and tongue fasciculations. *J Med Case Rep* 2025;19:362.
  [doi:10.1186/s13256-025-05416-7](https://doi.org/10.1186/s13256-025-05416-7)

## Movimientos oculares

- Engbert R, Kliegl R. Microsaccades uncover the orientation of covert attention.
  *Vision Res* 2003;43(9):1035-45.
  [doi:10.1016/S0042-6989(03)00084-1](https://doi.org/10.1016/S0042-6989(03)00084-1) —
  umbral de velocidad con estimador de mediana (λ = 6, 12 ms). `ocular/saccades.py`
- Paquete R `saccadr`, viñeta "Implemented methods" (valores por defecto de Engbert y
  Kliegl: λ = 6, duración y separación mínimas 12 ms).
  <https://ftp.fau.de/cran/web/packages/saccadr/vignettes/methods.html>
- Nyström M, Holmqvist K. An adaptive algorithm for fixation, saccade, and glissade
  detection in eyetracking data. *Behav Res Methods* 2010;42(1):188-204.
  [doi:10.3758/BRM.42.1.188](https://doi.org/10.3758/BRM.42.1.188) — Savitzky-Golay para
  posición y velocidad. `ocular/filters.py`
- Schweitzer R, Rolfs M. An adaptive algorithm for fast and reliable online saccade
  detection. *Behav Res Methods* 2020;52(3):1122-39.
  [doi:10.3758/s13428-019-01304-3](https://doi.org/10.3758/s13428-019-01304-3) — variante
  en línea del umbral de Engbert y Kliegl (para una futura versión en tiempo real).
- Nguyen DD et al. A data-driven operational definition of square-wave jerks and its
  diagnostic utility in progressive supranuclear palsy. *Eur J Neurol* 2026;33(10):e70790.
  [doi:10.1111/ene.70790](https://doi.org/10.1111/ene.70790) — definición de SWJ.
- Lemos J, Eggenberger E. Saccadic intrusions: review and update. *Curr Opin Neurol* 2013.
  (Consensus) — clasificación de intrusiones.
- Grossman SN et al. Opsoclonus and ocular flutter: evaluation and management.
  *Curr Opin Ophthalmol* 2023. (Consensus) — oscilaciones sin intervalo; flutter
  horizontal, opsoclono multiplanar.
- Zachou A et al. Clinical utility of square-wave jerks in neurology and psychiatry.
  *Front Ophthalmol* 2024. (Consensus)
- Christova P et al. Impaired eye movements in presymptomatic spinocerebellar ataxia
  type 6. *Arch Neurol* 2008;65(4):530-6.
  [doi:10.1001/archneur.65.4.530](https://doi.org/10.1001/archneur.65.4.530) — ganancia de
  persecución y SWJ como medidas cuantitativas.
- Carpenter RHS. *Movements of the Eyes*, 2.ª ed. Pion, 1988 — secuencia principal usada
  en el generador sintético (duración ≈ 2.2·A + 21 ms).

## Visión computacional con teléfono o cámara web

- Ablavatski A et al. Real-time pupil tracking from monocular video for digital puppetry.
  arXiv:2006.11341, 2020. <https://arxiv.org/abs/2006.11341> — 5 puntos de iris por ojo;
  error 7.16 % de la distancia entre ojos.
- Guía oficial de Face Landmarker para Python (MediaPipe).
  <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python>
- Chhimpa GR et al. Revolutionizing gaze-based human-computer interaction using iris
  tracking: a webcam-based low-cost approach with calibration, regression and real-time
  re-calibration. *IEEE Access* 2024. (Consensus) — MediaPipe + calibración de 5 puntos y
  regresión: ~1.1-1.3° de error.
- Kasemsap N et al. Screening for Parkinson's disease using "computer vision".
  *PLoS One* 2025;20(8):e0330373.
  [doi:10.1371/journal.pone.0330373](https://doi.org/10.1371/journal.pone.0330373) — toque
  de dedos con teléfono y MediaPipe Hands.
- Amprimo G et al. Deep learning for hand tracking in Parkinson's disease video-based
  assessment. *Artif Intell Med* 2024;154:102914.
  [doi:10.1016/j.artmed.2024.102914](https://doi.org/10.1016/j.artmed.2024.102914)
- Pech-Pacheco JL et al. Diatom autofocusing in brightfield microscopy: a comparative
  study. ICPR 2000 — varianza del laplaciano como medida de nitidez.

## Estadística

- Savitzky A, Golay MJE. *Anal Chem* 1964;36(8):1627-39.
  [doi:10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047)
- Berens P. CircStat: a MATLAB toolbox for circular statistics. *J Stat Softw* 2009;31(10).
  [doi:10.18637/jss.v031.i10](https://doi.org/10.18637/jss.v031.i10)
- Zhou Y et al. Fixation stability deficits in anisometropic amblyopia. *IOVS* 2025;66(1):14.
  [doi:10.1167/iovs.66.1.14](https://doi.org/10.1167/iovs.66.1.14) — uso clínico del BCEA.
- Shrout PE, Fleiss JL. Intraclass correlations: uses in assessing rater reliability.
  *Psychol Bull* 1979;86(2):420-8 — formas del CCI y datos de ejemplo de la prueba.
- Weir JP. Quantifying test-retest reliability using the intraclass correlation
  coefficient and the SEM. *J Strength Cond Res* 2005;19(1):231-40.
  [doi:10.1519/15184.1](https://doi.org/10.1519/15184.1)
- Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation
  coefficients for reliability research. *J Chiropr Med* 2016;15(2):155-63.
  [doi:10.1016/j.jcm.2016.02.012](https://doi.org/10.1016/j.jcm.2016.02.012)
- Carlstein E. *Ann Stat* 1986;14(3):1171-9 y Künsch HR. *Ann Stat* 1989;17(3):1217-41 —
  bootstrap por bloques.
- Platt JC. Probabilistic outputs for support vector machines and comparisons to
  regularized likelihood methods. *Advances in Large Margin Classifiers*, 1999.
