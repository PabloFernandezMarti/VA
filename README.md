# Práctica 2 — Visión Artificial (Segmentación de disco óptico y copa)

Registro de la evolución del método desarrollado en `main.py` para la segmentación del disco óptico y la copa en retinografías (dataset REFUGE), pensado como base de trabajo para la memoria de la práctica.

---

## 1. Exploración inicial: análisis por canales

Al comienzo no teníamos claro cómo abordar la segmentación, así que empezamos descomponiendo las retinografías en sus tres canales (**R**, **G** y **B**) y probando combinaciones como `(G + B) / 2` para observar cómo se distribuía la información en cada uno.

De esta exploración sacamos dos conclusiones clave:
- Las estructuras de interés (disco y copa) se corresponden con las **regiones más claras** de la imagen.
- Cada canal aporta información distinta:
  - El **canal R (rojo)** separa mejor el **disco óptico** (el círculo completo) respecto al fondo de la retina.
  - El **canal G (verde)** ofrece mayor contraste para diferenciar la **copa óptica** del anillo neuroretiniano (*rim*).

---

## 2. Primera aproximación: umbralización por mediana + desviación y cierre morfológico

Con las observaciones anteriores planteamos un primer método basado en dos máscaras independientes:

1. **Umbralización estadística (`mediana + k · desviación típica`):**
   - Una máscara sobre el **canal R** para extraer el disco (`k_r = 2.5`).
   - Otra máscara sobre el **canal G** para extraer la copa (`k_g = 5.0`).
2. **Problema encontrado — ruido por vasos sanguíneos:**
   - Al aplicar el umbral directamente, las venas que atraviesan el disco y la copa aparecían oscuras, fragmentando las máscaras y dejando huecos en su interior.
3. **Solución — operación morfológica de cierre:**
   - Aplicamos un **cierre morfológico** (`cv2.MORPH_CLOSE`) con un elemento estructurante elíptico (`50×50`) sobre ambas máscaras para rellenar los huecos causados por los vasos y conseguir formas más homogéneas.
4. **Cálculo inicial de la ROI:**
   - En esta fase la región de interés (ROI cuadrada de `600×600`) se obtenía calculando el **centroide de la máscara** tras el cierre (`cv2.moments`) y recortando alrededor de ese punto para visualizar y comparar con el *ground truth*.

### Limitación detectada
Aunque ajustando los factores `k_r` y `k_g` el resultado parecía funcionar bien en imágenes concretas, pronto comprobamos que **no era generalizable**: los cambios de iluminación y contraste entre distintas retinografías hacían que unos mismos valores fijos de `k` sobrestimasen o infraestimasen las máscaras en otras imágenes.

---

## 3. Umbralización automática con Otsu y nueva localización de la ROI

Para evitar depender de umbrales ajustados a mano, pasamos a usar la **umbralización automática mediante el algoritmo de Otsu**.

### Cambio en la detección de la ROI y refinamiento de canales (`G` → `GB` → `GR`)
Como Otsu divide la imagen en dos clases, aplicarlo sobre la retinografía completa separa el borde negro exterior del resto del ojo, en lugar de separar disco y copa. Por ello se invirtió el orden del flujo y se cambió cómo se calcula la ROI:
- **Antes:** centroide de la máscara umbralizada (`cv2.moments`).
- **Ahora:** localización directa del **punto más brillante** tras aplicar un suavizado Gaussiano fuerte (`sigma = 50`) para evitar falsos máximos puntuales, recortando ahí la ROI cuadrada de `600×600` antes de umbralizar.

Al evaluar esta localización sobre las **40 imágenes de desarrollo (`dev`)**, probamos distintos canales de entrada y observamos una limitación clara que nos llevó a refinar la combinación final:
- **Canal `G` solo:** acierta en `39/40` imágenes (`97.5 %`), pero falla en **`n0230`** (error de `1305.7 px`, cobertura `0 %`), porque esa retinografía tiene un **halo verdoso muy brillante en el borde inferior del campo de visión (FOV)** que supera al disco tras el suavizado.
- **Combinación `(G + B) / 2`:** mantiene `39/40` (`97.5 %`) y reduce ligeramente el error mediano (`52.0 px`), pero **sigue fallando en `n0230`** porque ese halo del borde inferior también tiene intensidad en el canal azul (`B`).
- **Combinación `(G + R) / 2` (solución adoptada):** logra **`40/40` (`100.0 %`)** de ROIs conteniendo el disco completo, con un error de centroide medio de `47.6 px` (mediana `51.9 px`, máximo `77.0 px`).
  - *Motivo físico:* usar solo `R` puede confundirse con zonas rojizas difusas de la retina, mientras que usar solo `G` o `(G + B) / 2` es sensible a halos verdosos/azulados en los bordes de la lente (`n0230`). La media `(G + R) / 2` exige brillo **simultáneo en rojo y verde** (tonalidad **amarillo-naranja brillante**), que corresponde precisamente a la firma de color del disco óptico y rechaza ambos tipos de falso positivo.

| Canal (`Gauss σ=50`, `ROI=600`) | ROIs 100 % disco (`dev`) | Error medio | Error mediano | Error máx. | Fallos |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `G` | 39/40 (97.5 %) | 80.4 px | 54.8 px | 1305.7 px | `n0230` (halo verdoso en borde) |
| `(G + B) / 2` | 39/40 (97.5 %) | 79.8 px | 52.0 px | 1351.5 px | `n0230` (halo verdoso-azulado) |
| **`(G + R) / 2`** | **40/40 (100.0 %)** | **47.6 px** | **51.9 px** | **77.0 px** | **Ninguno** |

### Otsu en dos etapas dentro de la ROI
1. **Primer intento (Otsu independiente en toda la ROI):**
   - Al aplicar Otsu directamente sobre toda la ROI en el canal `G`, la máscara de la copa captaba demasiada región exterior (parte del *rim*). Esto ocurre porque en la ROI hay tres clases (fondo de retina, *rim* y copa), y al dominar el fondo oscuro, Otsu colocaba el umbral entre el fondo y el disco entero en lugar de separar *rim* y copa.
2. **Solución adoptada (Otsu jerárquico en 2 etapas):**
   - **Etapa 1 — Disco (canal R en la ROI):** Otsu sobre los píxeles válidos de `roi_r` (`roi_r > 10`, excluyendo posibles bordes negros del exterior del ojo) seguido de cierre morfológico para obtener la máscara del disco.
   - **Etapa 2 — Copa (canal G dentro del disco):** Otsu restringido únicamente a los píxeles de `roi_g` que pertenecen al disco segmentado en la etapa 1, de modo que solo queden dos clases (*rim* vs. *copa*), seguido de cierre morfológico.

---

## 4. Transformada de Hough para elipses y refinamiento de bordes

Incluso tras el cierre morfológico, las máscaras de Otsu conservan muescas provocadas por vasos gruesos y contornos irregulares que se alejan de la forma suave del *ground truth*. Además, el disco y la copa suelen ser verticalmente elípticos e inclinados (por ejemplo, en `g0002` o `n0023`). Tras probar tanto Hough para círculos como Hough para elipses, **descartamos la variante de círculos y nos quedamos únicamente con elipses**, ya que se ajustan mejor a la geometría real del disco y de la copa.

Sobre la base de Otsu en 2 etapas y Hough para elipses, incorporamos tres refinamientos clave:

1. **Limpieza morfológica antes del cierre (`apertura + clear_border → cierre`):**
   - Antes del cierre elíptico (`50×50`), aplicamos una **apertura morfológica (`15×15`)** para eliminar pequeñas manchas externas de la retina y romper puentes finos que unían la retina con el disco.
   - A continuación aplicamos **`clear_border`** (`skimage.segmentation.clear_border`, con respaldo si la máscara quedase vacía) para eliminar cualquier componente conexa pegada a los bordes de la ROI `600×600`, aprovechando que el disco óptico es una región acotada en su interior.
2. **Extracción de bordes binarios (`mascara - erode(mascara)`):**
   - Se extrae el contorno interior de 1 píxel directamente sobre las máscaras binarias limpias mediante resta morfológica, evitando los parámetros adicionales y el ruido de textura que introduciría Canny sobre escala de grises.
3. **Guía simétrica con la mitad limpia del borde (`bordesGuiaMitadLimpia`) y prueba con espejo (`MIRROR_HORIZONTAL`):**
   - En las retinografías, el haz principal de vasos sanguíneos entra por el lado nasal (el lado exterior respecto al centro del ojo), deformando ese borde mientras que el lado que mira hacia la mácula resulta mucho más limpio.
   - Cortamos los bordes binarios por el centroide horizontal (`x_corte`), seleccionamos automáticamente la mitad limpia según la posición del disco (`x >= x_corte` si el disco está en la mitad izquierda de la imagen; `x <= x_corte` si está en la mitad derecha) y la reflejamos simétricamente respecto a `x_corte` para guiar el ajuste de **`houghElipse`** (Xie & Ji, 2002).
   - Se añade el parámetro `MIRROR_HORIZONTAL` (`cv2.flip(..., 1)`) para validar que el método funciona de forma simétrica también cuando el disco aparece en el lado derecho (pensando en el conjunto privado de evaluación).

---

## 5. Evaluación cuantitativa y validación de fronteras (`metricas.py` y `evaluar.py`)

Para abordar los **Objetivos 3 y 4** de forma rigurosa y evitar sobreajustar sobre las imágenes de evaluación final, dividimos el dataset público (50 imágenes: 25 normales y 25 con glaucoma) de manera estratificada 80/20 en `VA_P2_Public_Dataset/split.json`:
- **`dev` (40 imágenes):** 20 normales + 20 glaucoma, usado exclusivamente para diagnóstico, desarrollo y comparativas.
- **`test` (10 imágenes):** 5 normales + 5 glaucoma, reservado **intocable** hasta congelar el método final.

Se implementaron dos módulos dedicados:
- **`metricas.py`:**
  - *Localización:* error euclídeo de centroide y porcentaje del disco contenido en la ROI.
  - *Solapamiento de región:* Dice, IoU, Precisión (sobresegmentación) y Sensibilidad (subsegmentación).
  - *Error en frontera* (mediante transformada de distancia euclídea): **ASSD** (distancia simétrica media), **HD** (Hausdorff), **HD95** (percentil 95) y **BF-score** (tolerancia `5 px`).
  - *Objetivo 3 (CDR):* cálculo del *Cup-to-Disc Ratio* vertical (`altura_copa / altura_disco`) y su error absoluto frente al *ground truth*.
- **`evaluar.py`:** ejecuta el pipeline completo sobre `dev` (o `test`), imprime tablas resumen y los 5 peores casos por ASSD, y exporta los resultados por imagen a CSV en `ejecuciones/`.
- **6ª figura en `main.py` (`6_validacion_fronteras.png`):** mapa de error por píxel en la frontera predicha (Otsu vs. Hough, disco y copa) respecto al contorno *ground truth*.

---

## 6. Diagnóstico sobre `dev` y mejoras incorporadas

Al evaluar la versión anterior sobre las 40 imágenes de `dev` aparecieron **3 fuentes claras de fallo** que se analizaron y corrigieron paso a paso:

### 6.1. Protección del centro de la ROI en `limpiarBordes`
- **Problema:** cuando una zona brillante de retina unía el disco óptico con algún borde de la ROI (`n0293`, `g0021`, `n0205`), `clear_border` borraba el disco completo. Si además sobrevivía una mota pequeña aislada dentro de la ROI, la condición de respaldo `if np.any(limpia)` no saltaba y el disco acababa reducido a ruido (`Dice = 0.000`).
- **Solución adoptada:** sustituimos `clear_border` por una función propia con `cv2.connectedComponents` que elimina las componentes pegadas a los 4 bordes **protegiendo siempre la componente que contiene `centro_roi`** (o la más cercana si justo ese píxel cae en un hueco). Esto eliminó los borrados totales en Otsu (`Disco Otsu Dice: 0.768 → 0.818`).

### 6.2. Corrección de iluminación no uniforme en el canal `R` (Gauss FOV vs. White Top-Hat)
- **Problema:** en retinografías con un gradiente de iluminación fuerte de izquierda a derecha (`g0004`, `n0205`, `n0148`, `g0021`, `n0013`), el histograma de `roi_r` se vuelve **trimodal** (retina oscura + retina clara + disco). Otsu binario acaba cortando entre retina oscura y retina clara, fusionando media retina con el disco y dejando todavía 3 fallos totales (`Dice = 0.000`) en Hough.
- **Solución planteada:** estimar y sustraer el mapa de iluminación de fondo (baja frecuencia) sobre el **canal `R` completo** antes de recortar la ROI —excluyendo el fondo negro exterior para no crear halos artificiales en el borde del ojo— y mantener intactos `(G + R) / 2` para localización y `roi_g` original para la Etapa 2 (copa).
- **Dos alternativas evaluadas sobre las 40 imágenes de `dev`:**
  1. **Suavizado Gaussiano normalizado al FOV (`σ = 150`) — solución adoptada en `main.py`:**
     $$\text{fondo} = \frac{\text{GaussianBlur}(R \cdot \text{fov},\, \sigma)}{\text{GaussianBlur}(\text{fov},\, \sigma)}, \qquad R_{\text{corr}} = \text{clip}(R - \text{fondo} + 128,\, 0,\, 255)$$
     Al dividir por la Gaussiana de la máscara `fov` (`R > 10`), los píxeles negros exteriores no arrastran hacia abajo la estimación en el borde del ojo. Elimina los 3 ceros de Hough, dispara la precisión del disco (`0.884 → 0.976`) y consigue la mejor mediana de Disco (`0.874` Otsu / `0.873` Hough) y de Copa/CDR en Hough.
  2. **White Top-Hat morfológico (`R - apertura(R, disco)`) — alternativa documentada para la memoria:**
     Apertura circular de diámetro `420 px` (mayor que el disco más grande del dataset, `~373 px`), ejecutada a escala `1/4` por eficiencia y rellenando antes el exterior del FOV con la intensidad local más cercana de la retina (`distance_transform_edt` sobre el FOV ligeramente erosionado). Resulta muy rápida (`19 s` las 40 imágenes) y estable (menor desviación típica en Hough, `±0.093`, y menor erosión en discos grandes como `g0017`/`g0034`), con un `CDR MAE` en Otsu muy bajo (`0.100`, mediana `0.056`), aunque con mediana de Dice en disco ligeramente inferior (`0.854` vs. `0.873`).

### 6.3. Filtrado a la componente conexa principal (`componentePrincipal`) tras el cierre
- **Problema:** incluso tras `apertura + limpiarBordes`, en 8 de las 40 imágenes de `dev` (`g0029`, `n0293`, `n0148`, `g0034`, `n0230`, `n0013`, `g0021`, `g0001`) sobrevivían islotes blancos sueltos en el interior de la ROI que no tocaban ningún borde. Aunque fueran pequeños (`~500–8500 px`), sus bordes estiraban `span` y desplazaban `x_corte` en `houghElipse`, desplomando el Dice de Hough respecto a Otsu (por ejemplo, `g0029`: Otsu `0.841` → Hough `0.565`; `n0293`: Otsu `0.916` → Hough `0.672`; `n0148`: Otsu `0.791` → Hough `0.493`).
- **Solución adoptada:** tras el cierre morfológico (`50×50`), etiquetamos con `cv2.connectedComponentsWithStats` y nos quedamos únicamente con la componente de mayor área.
  - **Por qué *después* del cierre y no antes:** en imágenes como `g0007` o `n0138`, un vaso grueso parte el disco real en dos trozos tras la apertura; el cierre de `50×50` los reunifica en una sola componente antes de filtrar.
  - **Por qué se mantiene `limpiarBordes` *antes* del cierre:** evita que manchas pegadas al borde queden cerca del disco y el cierre de `50×50` las suelde formando una sola componente inseparable.
- **Resultado:** rescata de golpe los fallos de Hough (`g0029: +0.282`, `n0148: +0.283`, `n0293: +0.255`) y sube el **Dice medio de Disco en Hough a `0.860` (mediana `0.893`)** con `HD95 = 38.9 px` y **0 fallos totales**. *(Nota: en la copa afectó solo a `g0008` y `g0023`, bajando ligeramente en `g0023` por un vaso que divide la copa en dos trozos.)*

### 6.4. Corrección del sesgo temporal en la copa y refactorización modular (`main_borrador.py`)
- **Problema diagnosticado en `dev`:** al analizar las segmentaciones de la copa frente al *ground truth*, se detectó un desplazamiento sistemático hacia el centro del ojo (lado temporal) de **`+40.8 px`** en Otsu y **`+39.9 px`** en Hough (`+51.8 px` en normales y `+28.0 px` en glaucoma), cuando en el *ground truth* la copa está casi centrada respecto al disco (`+8.9 ± 10.2 px`). Este sesgo tenía tres causas combinadas:
  1. **Gradiente de intensidad dentro del disco:** en las `40/40` imágenes de `dev`, la mitad temporal del disco es mucho más brillante que la nasal en `G` (`+38.4` niveles en el *rim* y `+67.1` en la copa), por iluminación, oclusión vascular y menor grosor del *rim* temporal.
  2. **Vasos oscuros antes de Otsu:** al aplicar Otsu binario sobre `roi_g` sin filtrar vasos, las venas oscuras del lado nasal tiran hacia abajo del umbral (dejando entrar el *rim* temporal brillante como copa) y recortan el borde nasal (que el cierre binario posterior no puede recuperar).
  3. **Reflejo simétrico sobre un centroide ya sesgado:** `bordesGuiaMitadLimpia` calculaba `x_corte_g` sobre `cierre_g` ya desplazado y reflejaba la mitad temporal, consolidando el desplazamiento en la elipse de Hough.
- **Solución implementada en el borrador (`main_borrador.py`, con parámetros configurables):**
  1. **Canal base `GB` (`(G + B) / 2`, `CANAL_COPA`):** configurable entre `G`, `B` y `GB`. El *rim* naranja absorbe el canal azul mientras que la palidez blanquecina de la copa lo refleja, reduciendo la confusión con el *rim* temporal.
  2. **Cierre morfológico en escala de grises antes de Otsu (`TAM_CIERRE_VASOS = 25`):** rellena las venas oscuras con el brillo del tejido vecino *antes* de calcular el umbral de Otsu.
  3. **Sustracción del plano/rampa lineal dentro del disco (`QUITAR_RAMPA_COPA = True`):** ajusta por mínimos cuadrados un plano $a(x - x_c) + b(y - y_c) + c$ sobre los píxeles del disco y resta la componente inclinada $a(x - x_c) + b(y - y_c)$, igualando el brillo base entre el lado izquierdo y el derecho antes de umbralizar.
  4. **Contorno completo sin espejo en la copa (`ESPEJO_COPA = False`):** se mantiene `bordesGuiaMitadLimpia` para el disco, pero `houghElipse` ajusta la copa directamente sobre su contorno completo ya limpio.
- **Refactorización modular y ampliación de figuras:** el borrador se dividió en tres módulos —`main_borrador.py` (configuración y flujo principal), `auxiliares_borrador.py` (preprocesado, Otsu, morfología y Hough) y `visualizacion_borrador.py` (las 6 figuras con todos los pasos intermedios: los 3 canales RGB y mapa de localización en la Fig. 1, cada etapa morfológica del disco en la Fig. 2, preprocesado anti-sesgo de la copa con el plano ajustado y su pendiente en la Fig. 3, y bordes completos antes de Hough en la Fig. 4).
- **Resultado sobre `dev` (`40` imágenes, guardado en `ejecuciones_borrador/`):** el sesgo horizontal de la copa en Hough se reduce casi a la mitad (**`+39.9 px → +21.7 px`**, mediana `+41.5 → +23.5 px`; glaucoma `+14.1 px`, normales `+29.2 px`), el **Dice medio de Copa en Hough sube a `0.658` (mediana `0.662`)** (`Glaucoma: 0.686 / med 0.706`; `Normales: 0.630 / med 0.637`) y el **CDR MAE baja a `0.0872` en Hough (`0.0682` en Otsu)**, manteniendo intacto el rendimiento del disco (`0.860`, mediana `0.893`).

---

## 7. Evolución cuantitativa sobre `dev` (40 imágenes)

| Versión del método (`dev`, 40 imágenes) | Disco Otsu Dice (`med`) | Disco Hough Dice (`med`) | Disco Hough ASSD / HD95 | Copa Hough Dice (`med`) | CDR MAE Hough (`med`) | Fallos (`Dice=0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base: Otsu 2 etapas + `clear_border` + Hough | `0.768` (`0.852`) | `0.767` (`0.853`) | — | `0.535` (`0.588`) | `0.3057` (`0.1148`) | 4 disco / 4 copa |
| + `limpiarBordes` protegiendo `centro_roi` | `0.818` (`0.852`) | `0.774` (`0.853`) | `32.5` / `66.1 px` | `0.595` (`0.603`) | `0.2917` (`0.1100`) | 3 disco / 0 copa |
| + Corrección iluminación **White Top-Hat** *(alt.)* | `0.843` (`0.853`) | `0.839` (`0.854`) | `23.0` / `48.6 px` | `0.596` (`0.584`) | `0.1234` (`0.1139`) | **0** |
| + Corrección iluminación **Gauss FOV** (`σ=150`) | `0.855` (`0.874`) | `0.837` (`0.873`) | `24.1` / `51.8 px` | `0.603` (`0.601`) | `0.1211` (`0.1201`) | **0** |
| `main.py`: + `componentePrincipal` | `0.858` (`0.883`) | `0.860` (`0.893`) | `19.6` / `38.9 px` | `0.599` (`0.601`) | `0.1193` (`0.1149`) | **0** |
| **Borrador (`main_borrador.py`): copa `GB` + sin vasos + sin rampa + sin espejo** | **`0.858` (`0.883`)** | **`0.860` (`0.893`)** | **`19.6` / `38.9 px`** | **`0.658` (`0.662`)** | **`0.0872` (`0.0828`)** | **0** |

---

## 8. Seguimiento de pruebas y próximos pasos

- **Registro de ejecuciones:**
  - `main.py` guarda cada ejecución individual en `ejecuciones/<imagen>_<metodo_tag>/` con las 6 figuras y `params.txt`.
  - La ejecución completa sobre las 40 imágenes de `dev` con el borrador refactorizado (`main_borrador.py` + `auxiliares_borrador.py` + `visualizacion_borrador.py`) está guardada en `ejecuciones_borrador/` (6 figuras ampliadas + `params.txt` por imagen y resumen cuantitativo en `ejecuciones_borrador/metricas_dev_borrador_copa_sin_sesgo.csv`).
- **Pendiente de abordar:**
  - Revisar visualmente los resultados de `ejecuciones_borrador/` en `dev` (en especial los casos más difíciles en copa: `n0349`, `n0223`, `n0230`, `n0196`, `n0074`, `g0014`, `g0001`) y valorar si incorporar además un *prior* espacial suave centrado en el disco.
  - Una vez validado el borrador, consolidar la versión modular definitiva y actualizar `evaluar.py`.
  - Revisar casos puntuales donde la corrección de iluminación deja Otsu ligeramente conservador en disco (`g0004`, `g0017`, `g0034`).
  - Una vez congelado el pipeline en `dev`, ejecutar una única evaluación final sobre `test` (`split.json`) y posteriormente sobre el conjunto privado de 24 imágenes.

Importante: mirar si se puede ajustar algo más otsu
Explicar en memoria porque hacemos mascara - erode(mascara) y no canny
