# PUCPandas · Modelo de downscaling GFS → WRF

![thumnail](img/render-test-thumnail.png)

**Hackathon IA PUCP 2026 · DSC PUCP × IA-PUCP**

Convierte el pronóstico global GFS (~27 km, grilla 17 × 13) en mapas de 3 km (grilla 70 × 35) de humedad, temperatura y viento para la Cordillera Blanca.

> **Este README explica el modelo y el notebook que lo construye paso a paso.** El producto (la app, su flujo y sus próximos pasos) está en `PRODUCT_REPORT.md`.

| | |
|---|---|
| Notebook | `PUCPandas_paso_a_paso.ipynb` (Colab o Kaggle) |
| Modelo final | 0.6 × modelo del equipo + 0.4 × PucpPandaPrime + δ |
| Redes | 36: 15 del equipo + 21 de Prime, más 3 ridge por píxel |
| Pesos | `modelo_final.pt`, unos 267 MB con todos los pesos y el relieve. Supera los 100 MB de GitHub, así que va por link: **[completar]** |
| Leaderboard público | 0.50661 |
| Data | solo la oficial de la competencia |

## Estructura

```text
├── README.md                       ← esta guía (el modelo)
├── PRODUCT_REPORT.md               ← el producto
├── PUCPandas_paso_a_paso.ipynb     ← el modelo construido paso a paso, hasta el submission.csv
└── modelo_final.pt                 ← pesos del modelo final (link arriba)
```

El notebook escribe al inicio tres archivos de código con `%%writefile`, así que corre solo, sin el resto del repositorio:

| Archivo | Qué contiene |
|---|---|
| `modelo_final.py` | Las 36 redes, los ridge, la mezcla, δ y la clase `ModeloFinal` |
| `entrenar_equipo.py` | Entrenamiento del modelo del equipo (15 redes y el ridge de las 00 UTC) |
| `PucpPandaPrime.py` | Entrenamiento de PucpPandaPrime (21 U-Net y 2 ridge por píxel) |

## 1. La data

El notebook la busca sola en la carpeta `PUCPandas` de tu Drive, en `data/`, o en el input de Kaggle. Acepta los `.npz` o el `.zip` de la competencia tal cual.

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4) GFS · `Y` (2935, 70, 35, 4) WRF · `times`, del 18 feb al 30 jun 2024 |
| `test.npz` | `X` (792, 17, 13, 4) · `times`, del 2 jul al 4 ago 2024 |
| `static.npz` | `dem` (70, 35) en metros y las coordenadas de ambas grillas |
| `sample_submission.csv` | Orden de las filas del envío |

**Convenciones**

- Variables, en este orden: `RH` (%), `T` (K), `U` (m/s), `V` (m/s).
- GFS: **fila 0 = norte**. WRF y DEM: **fila 0 = sur**. En ambos, la columna 0 es el oeste.
- `times` va en formato `YYYYMMDDHH` y en **UTC** (hora de Perú = UTC − 5).
- **Validación:** 16–30 de junio de 2024, un corte temporal y nunca aleatorio. Se mide solo en las horas 00, 03, …, 21 UTC, igual que Kaggle.

**Métrica oficial**

$$\text{puntaje} = 1 - \frac{1}{4}\sum_{v \in \{RH,\,T,\,U,\,V\}} \frac{\text{RMSE}_v}{S_v}, \qquad S = [25.360,\ 2.0652,\ 2.6776,\ 2.0876]$$

Con 0 el modelo iguala a la climatología; con 1 sería perfecto.

## 2. Cómo correr el notebook

**En Google Colab**

1. En tu Drive, crea la carpeta **`PUCPandas`** y sube la data de la competencia y `modelo_final.pt`.
2. Elige **Entorno de ejecución → Cambiar tipo → GPU (T4)**. Sin GPU también corre, pero el paso 7 entrena 2 épocas en lugar de 12.
3. Usa **Entorno de ejecución → Ejecutar todo** y acepta el permiso de Drive.

**En Kaggle:** *Add Input* → la competencia y un dataset con `modelo_final.pt`; luego *GPU T4* → *Run All*.

**Modos** (primera celda):

| `MODO` | Qué hace | Tiempo |
|---|---|---|
| `'cargar'` (por defecto) | Usa `modelo_final.pt` y reproduce la submission final al milésimo | ~5 min con GPU, ~10 min sin GPU |
| `'entrenar'` | Entrena las 36 redes desde cero con semillas fijas (0, 1, 2), ajusta la mezcla y δ, y predice el test | ~2 h con GPU T4 |

En GPU el entrenamiento no es determinista bit a bit, así que con `'entrenar'` el puntaje puede moverse en el cuarto decimal.

## 3. El notebook, paso a paso

Los pasos 1 a 7 construyen cada idea en una versión **didáctica y liviana**, y miden su puntaje en la validación. Para esos pasos solo se entrena con el train hasta el 15 de junio. El paso 8 es el modelo real.

| Paso | Idea | Qué se hace | Qué mide |
|---|---|---|---|
| 0 | Configuración | Elige `MODO`, escribe el código del modelo, carga la data y elige GPU o CPU | — |
| 1 | Ver los datos | Muestra el GFS de 27 km, el WRF de 3 km y el relieve de la misma hora | — |
| 2 | Línea base | Interpola el GFS a la grilla de 3 km (bilineal) | Puntaje sin modelo |
| 3 | + sesgo | Suma el error medio de cada píxel para cada hora del día | Puntaje de la base |
| 4 | Relieve | Calcula los 12 mapas del relieve y los grafica | — |
| 5 | Hallazgo | Muestra el salto de temperatura entre las 23 y las 00 UTC, y el puntaje por hora | El WRF se reinicia a las 00 UTC |
| 6 | Especialista 00 UTC | Ajusta un ridge por píxel con los 4 × 4 puntos GFS más cercanos (64 entradas), solo con las horas 00 | Puntaje a las 00 UTC: base frente a especialista |
| 7 | U-Net chica | Entrena una U-Net que aprende el residuo sobre la base; a las 00 UTC la combina 0.7 × especialista + 0.3 × red | Puntaje de base + red, y con el especialista |
| — | Resumen | Tabla con el puntaje de validación de cada paso | — |
| 8 | Modelo final | Carga `modelo_final.pt` o entrena todo, según `MODO` | — |
| 9 | Submission | Predice el test y escribe `submission.csv` (646 800 filas); en Colab lo descarga | — |
| 10 | Resultado | Compara el GFS y nuestra temperatura a las 18 UTC del 10 de julio | — |

### Paso 3 · La base

$$\hat Y_{\text{base}} = \mathrm{GFS}_{\uparrow 3\,\mathrm{km}} + b(\text{píxel},\, h), \qquad b(\text{píxel},h) = \overline{\,Y - \mathrm{GFS}_{\uparrow 3\,\mathrm{km}}\,}\big|_{\text{hora } h}$$

### Paso 4 · Los 12 mapas del relieve

Todos salen del `dem` oficial y se normalizan: se les resta la media y se dividen entre la desviación estándar.

| # | Mapa | Cálculo |
|---|---|---|
| 1 | Altura | `dem` |
| 2–3 | Pendiente al este y al norte | gradiente del `dem` |
| 4–5 | Latitud y longitud | grilla oficial |
| 6–9 | Valle o cresta (k = 5, 7, 15, 31) | altura menos el promedio de una ventana k × k (≈ 15, 21, 45 y 93 km) |
| 10–11 | Orientación (seno y coseno) | dirección de la pendiente |
| 12 | Curvatura | suma de las segundas derivadas |

$$r_k(i,j) = z(i,j) - \frac{1}{k^2}\sum_{(a,b)\,\in\, V_k(i,j)} z(a,b)$$

Si es positivo, el punto es una cresta. Si es negativo, es un fondo de valle.

### Paso 7 · La red aprende solo la corrección

$$\hat Y = \underbrace{\mathrm{GFS}_{\uparrow 3\,\mathrm{km}} + b(\text{píxel},h)}_{\text{base}} + g_\theta(\text{base},\ \text{relieve},\ h)$$

La U-Net baja la resolución dos veces para ver el valle completo y vuelve a subirla, uniendo ambas escalas. Recibe 19 canales: la base (4), el relieve (12) y la hora (seno, coseno y hora UTC).

## 4. El modelo final (paso 8)

Son las mismas ideas a escala completa.

$$\hat Y = 0.6\,\hat Y_{\text{equipo}} + 0.4\,\hat Y_{\text{Prime}} + \delta$$

| Parte | Qué es |
|---|---|
| **Modelo del equipo** | 5 recetas (CNN, 3 U-Net y un Transformer) × 3 semillas = **15 redes**, promediadas. Cada una corrige la base del paso 3 y recibe el GFS de las horas vecinas (t−3 … t+3), el GFS del día completo cada 3 h, el relieve y las horas desde el reinicio. Se usa el promedio exponencial (EMA) de sus pesos. |
| **Especialista 00 UTC** | A las 00 UTC, la salida del equipo es 0.7 × ridge por píxel (paso 6) + 0.3 × redes. |
| **PucpPandaPrime** | 7 variantes de U-Net × 3 semillas = **21 redes**, más 2 ridge por píxel (uno general y otro de las 00 UTC). Se mezclan con pesos por hora y variable ajustados en la validación, y cada hora se alisa con sus vecinas. |
| **δ** | Error medio de la mezcla Prime en la validación, por hora y píxel. Se suma con peso 0.3 el 1 de julio de 2024, que baja a 0 en 35 días. |

Para reproducir la submission exacta, cada miembro de Prime se redondea a float16 antes de mezclar (`fp16=True`).

**Por qué funciona**

1. **Conoce la montaña:** los 12 mapas del relieve le dicen dónde hay valles, crestas y laderas al sol.
2. **Usa el reloj del WRF:** el error es mínimo justo después del reinicio de las 00 UTC y crece con las horas. Por eso hay un especialista a esa hora, y las redes saben cuánto tiempo pasó desde el reinicio.
3. **Aprende solo lo que falta:** cada red predice el residuo sobre la base, no el mapa completo.
4. **Promedia muchas opiniones:** 36 redes que se equivocan distinto y cuyos errores se compensan al combinarlas.
5. **Valida honesto:** cada idea se aceptó solo si mejoraba en la validación del 16 al 30 de junio.

## 5. Salidas

| Archivo | Cuándo | Contenido |
|---|---|---|
| `submission.csv` | siempre | `id, RH, T, U, V`, con 646 800 filas (264 horas × 2 450 píxeles), en el formato de Kaggle |
| `pesos_entrenados/modelo_final.pt` | `MODO = 'entrenar'` | Los pesos nuevos, en el mismo formato que `modelo_final.pt` |

El paso 9 imprime las medias y desviaciones del `submission.csv` junto a las de la submission enviada. Si coinciden, es la misma.

## 6. Limitaciones del modelo

- **Aprende a imitar al WRF**, no a la realidad: hereda sus errores.
- **No mejora la lluvia ni las tormentas convectivas:** predice RH, T, U y V a partir del GFS.
- **V (viento sur → norte) es la variable más difícil**, sobre todo por la tarde, lejos del reinicio.
- **El train cubre de febrero a junio de 2024.** En otras estaciones (julio a diciembre) el modelo no vio ejemplos.
- **La validación usa solo 15 días.** La corrección δ asume que el sesgo reciente se parece al del inicio del test.

## Integrantes

- Jhosadac Helfer Molina Loja
- Enrique Jefferson Rosales Silupu
- Frankli Zeña Zeña
- Aurelio Andre Lam Kau

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
