import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
#from skimage.transform import hough_ellipse

from metricas import (
    evaluarLocalizacion,
    evaluarSegmentacion,
    mapaErrorFrontera,
)


# ==============================================================================
# CONFIGURACIÓN GENERAL
# ==============================================================================
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0021.jpg"
CARPETA_MASKS = "./VA_P2_Public_Dataset/Masks"
CARPETA_SALIDA = "ejecuciones"
METODO_TAG = "otsu2_gauss_fov_comp_hough"

MIRROR_HORIZONTAL = False  # Simula un ojo reflejado (disco en el lado opuesto)
SIGMA_GAUSS = 50
SIGMA_FONDO = 150          # Sigma grande para estimar la iluminación de fondo (baja frecuencia)
UMBRAL_FOV = 10            # Umbral en canal R para separar la retina del fondo negro exterior
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0  # Tolerancia (px) para el Boundary F1-score (BF-score)


# ==============================================================================
# 1. CARGA DE DATOS Y GUARDADO DE RESULTADOS
# ==============================================================================
def cargarImagenYgt(ruta_imagen, carpeta_masks=CARPETA_MASKS, mirror=MIRROR_HORIZONTAL):
    """Carga la imagen RGB y las máscaras binarias de Ground Truth (con mirror horizontal opcional)."""
    img_bgr = cv2.imread(ruta_imagen)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    nombre_img = os.path.splitext(os.path.basename(ruta_imagen))[0]
    ruta_gt = os.path.join(carpeta_masks, f"{nombre_img}.png")
    gt = cv2.imread(ruta_gt, cv2.IMREAD_GRAYSCALE)

    gt_disco = (gt >= 1).astype(np.uint8)
    gt_copa = (gt == 2).astype(np.uint8)

    if mirror:
        img_rgb = cv2.flip(img_rgb, 1)
        gt_disco = cv2.flip(gt_disco, 1)
        gt_copa = cv2.flip(gt_copa, 1)

    return nombre_img, img_rgb, gt_disco, gt_copa


def guardarEjecucion(figuras, params=None, carpeta_base=CARPETA_SALIDA):
    """Guarda un diccionario {nombre_archivo: fig} y params.txt en ejecuciones/<nombre>/."""
    partes = [str(params[k]) for k in ("imagen", "metodo_tag") if params and k in params]
    carpeta = os.path.join(carpeta_base, "_".join(partes) if partes else "ejecucion")
    os.makedirs(carpeta, exist_ok=True)

    for nombre_archivo, fig in figuras.items():
        if fig is not None:
            fig.savefig(os.path.join(carpeta, nombre_archivo), dpi=150, bbox_inches="tight")

    if params:
        with open(os.path.join(carpeta, "params.txt"), "w") as f:
            for clave, valor in params.items():
                f.write(f"{clave}: {valor}\n")

    print(f"Ejecución guardada en: {carpeta}")


# ==============================================================================
# 2. PREPROCESADO Y PASO 1: CORRECCIÓN GAUSS FOV, LOCALIZACIÓN Y RECORTE DE ROI
# ==============================================================================
def corregirIluminacionGaussFov(canal_r, sigma_fondo=SIGMA_FONDO, umbral_fov=UMBRAL_FOV):
    """
    Estima la iluminación de fondo de baja frecuencia sobre el canal R completo
    mediante convolución Gaussiana normalizada al campo de visión (FOV):
        fondo = Gauss(R * fov) / Gauss(fov)
    De este modo los píxeles negros exteriores no arrastran hacia abajo la media
    en el borde del ojo y se evitan halos brillantes artificiales.
    Devuelve (r_corregido_uint8, fondo_estimado_uint8, mascara_fov_bool).
    """
    fov_bool = canal_r > umbral_fov
    fov = fov_bool.astype(np.float32)
    r_f = canal_r.astype(np.float32)

    num = cv2.GaussianBlur(r_f * fov, (0, 0), sigmaX=sigma_fondo)
    den = cv2.GaussianBlur(fov, (0, 0), sigmaX=sigma_fondo)

    fondo = np.zeros_like(r_f)
    validos = den > 1e-3
    fondo[validos] = num[validos] / den[validos]

    # Sustracción del fondo + desplazamiento a 128 para mantener rango uint8 dentro del FOV
    r_corr = np.clip(r_f - fondo + 128.0, 0.0, 255.0)
    r_corr[~fov_bool] = 0.0

    fondo_vis = np.clip(fondo, 0.0, 255.0)
    fondo_vis[~fov_bool] = 0.0

    return np.round(r_corr).astype(np.uint8), np.round(fondo_vis).astype(np.uint8), fov_bool


def localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, sigma_gauss=SIGMA_GAUSS, tam_roi=TAM_ROI,
                         sigma_fondo=SIGMA_FONDO, umbral_fov=UMBRAL_FOV):
    """Localiza el disco mediante máximo tras Gaussiano en (G+R)/2 y recorta la ROI cuadrada."""
    r, g, b = cv2.split(img_rgb)
    gb = (g.astype(np.float32) + b.astype(np.float32)) / 2.0
    gr = (g.astype(np.float32) + r.astype(np.float32)) / 2.0

    # Corrección de iluminación sobre el canal R completo antes de recortar la ROI
    r_corr, fondo_r, fov_mask = corregirIluminacionGaussFov(r, sigma_fondo=sigma_fondo, umbral_fov=umbral_fov)

    suavizado = cv2.GaussianBlur(gr, (0, 0), sigmaX=sigma_gauss)
    _, _, _, (cx, cy) = cv2.minMaxLoc(suavizado)

    h, w = img_rgb.shape[:2]
    mitad = tam_roi // 2
    x1 = max(0, min(cx - mitad, w - tam_roi))
    y1 = max(0, min(cy - mitad, h - tam_roi))
    x2 = min(w, x1 + tam_roi)
    y2 = min(h, y1 + tam_roi)

    return {
        "r": r, "g": g, "b": b, "gb": gb, "gr": gr,
        "fondo_r": fondo_r,
        "r_corr": r_corr,
        "fov_mask": fov_mask,
        "centro": (cx, cy),
        "bbox": (x1, y1, x2, y2),
        "roi_rgb": img_rgb[y1:y2, x1:x2],
        "roi_r_orig": r[y1:y2, x1:x2],
        "roi_r": r_corr[y1:y2, x1:x2],
        "roi_fov": fov_mask[y1:y2, x1:x2],
        "roi_g": g[y1:y2, x1:x2],
        "roi_gt_disco": gt_disco[y1:y2, x1:x2],
        "roi_gt_copa": gt_copa[y1:y2, x1:x2],
        "centro_roi": (cx - x1, cy - y1),
    }


# ==============================================================================
# 3. PASO 2: SEGMENTACIÓN OTSU EN 2 ETAPAS Y CIERRE MORFOLÓGICO
# ==============================================================================
"""Calcula el umbral de Otsu restringido a los píxeles donde mascara_valida es True."""
def calcularUmbralOtsu(imagen, mascara_valida):
    pixeles = imagen[mascara_valida]
    datos = pixeles.reshape(-1, 1) if pixeles.size > 0 else imagen
    umbral, _ = cv2.threshold(datos, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


def limpiarBordes(mascara_bin, centro_roi=None):
    """
    Elimina las componentes conexas pegadas a los 4 bordes de la ROI,
    PERO protege siempre la componente que contiene centro_roi (o la más cercana
    si justo ese píxel cae en un hueco) para no borrar nunca el disco/copa.
    """
    num_labels, labels = cv2.connectedComponents(mascara_bin)
    if num_labels <= 1:
        return mascara_bin

    # Identificar la componente principal asociada al centro de la ROI
    lbl_protegida = 0
    if centro_roi is not None:
        rx, ry = int(centro_roi[0]), int(centro_roi[1])
        if 0 <= ry < labels.shape[0] and 0 <= rx < labels.shape[1]:
            lbl_protegida = int(labels[ry, rx])
        if lbl_protegida == 0:
            ys, xs = np.nonzero(labels)
            if xs.size > 0:
                idx = int(np.argmin((xs - rx) ** 2 + (ys - ry) ** 2))
                lbl_protegida = int(labels[ys[idx], xs[idx]])

    en_borde = np.unique(np.concatenate([
        labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1],
    ]))

    limpia = mascara_bin.copy()
    for lbl in en_borde:
        if lbl != 0 and lbl != lbl_protegida:
            limpia[labels == lbl] = 0

    return limpia if np.any(limpia) else mascara_bin


def componentePrincipal(mascara_bin):
    """Mantiene únicamente la componente conexa de mayor área de una máscara binaria."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mascara_bin)
    if num_labels <= 2:  # Solo fondo (0) o una única componente (1) -> ya está limpia
        return mascara_bin

    # Saltamos la etiqueta 0 (fondo) y nos quedamos con la componente de mayor área
    areas = stats[1:, cv2.CC_STAT_AREA]
    lbl_mayor = 1 + int(np.argmax(areas))
    return (labels == lbl_mayor).astype(np.uint8)


def segmentarOtsuDosEtapas(roi_r, roi_g, tam_apertura=TAM_APERTURA, tam_cierre=TAM_CIERRE,
                           centro_roi=None, roi_fov=None):
    kernel_apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_apertura, tam_apertura))
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre, tam_cierre))

    mascara_valida_r = roi_fov if roi_fov is not None else (roi_r > UMBRAL_FOV)

    # Etapa 1: Otsu en canal R corregido (FOV) + apertura + limpiar bordes + cierre + componente principal -> Disco.
    umbral_r = calcularUmbralOtsu(roi_r, mascara_valida_r)
    mascara_r = ((roi_r > umbral_r) & mascara_valida_r).astype(np.uint8)
    apertura_r = limpiarBordes(cv2.morphologyEx(mascara_r, cv2.MORPH_OPEN, kernel_apertura), centro_roi=centro_roi)
    cierre_r = componentePrincipal(cv2.morphologyEx(apertura_r, cv2.MORPH_CLOSE, kernel_cierre))

    # Etapa 2: Otsu en canal G original restringido al disco + apertura + limpiar bordes + cierre + componente principal -> Copa.
    roi_g_disco = roi_g * cierre_r
    umbral_g = calcularUmbralOtsu(roi_g, cierre_r == 1)
    mascara_g = ((roi_g > umbral_g) & (cierre_r == 1)).astype(np.uint8)
    apertura_g = limpiarBordes(cv2.morphologyEx(mascara_g, cv2.MORPH_OPEN, kernel_apertura), centro_roi=centro_roi)
    cierre_g = componentePrincipal(cv2.morphologyEx(apertura_g, cv2.MORPH_CLOSE, kernel_cierre))

    return {
        "umbral_r": umbral_r, "mascara_r": mascara_r, "apertura_r": apertura_r, "cierre_r": cierre_r,
        "roi_g_disco": roi_g_disco,
        "umbral_g": umbral_g, "mascara_g": mascara_g, "apertura_g": apertura_g, "cierre_g": cierre_g,
    }


# ==============================================================================
# 4. PASO 3: BORDES BINARIOS Y TRANSFORMADA DE HOUGH (ELIPSES)
# ==============================================================================
"""Extrae el contorno interior (1 píxel) mediante resta morfológica A - (A ⊖ B)."""
def extraerBordesBinarios(mascara_bin):
    kernel_3 = np.ones((3, 3), np.uint8)
    return (mascara_bin - cv2.erode(mascara_bin, kernel_3)).astype(np.uint8)


def bordesGuiaMitadLimpia(bordes_bin, mascara_bin, usar_mitad_derecha=True):
    """
    Corta los bordes binarios a la mitad vertical (en el centroide X de la máscara)
    y se queda solo con la mitad que mira hacia el centro del ojo:
      - Si el disco está a la izquierda (usar_mitad_derecha=True): usa x >= x_corte.
      - Si el disco está a la derecha   (usar_mitad_derecha=False): usa x <= x_corte.
    Después refleja esa mitad respecto a x_corte para guiar una elipse simétrica.
    """
    ys_m, xs_m = np.nonzero(mascara_bin)
    if xs_m.size == 0:
        return bordes_bin.copy(), bordes_bin.copy(), bordes_bin.shape[1] // 2

    x_corte = int(round(xs_m.mean()))

    bordes_mitad = bordes_bin.copy()
    if usar_mitad_derecha:
        bordes_mitad[:, :x_corte] = 0
    else:
        bordes_mitad[:, x_corte + 1:] = 0

    # Reflejar la mitad limpia respecto al eje x = x_corte para completar la elipse guía
    bordes_guia = bordes_mitad.copy()
    ys_d, xs_d = np.nonzero(bordes_mitad)
    xs_ref = 2 * x_corte - xs_d
    validos = (xs_ref >= 0) & (xs_ref < bordes_bin.shape[1])
    bordes_guia[ys_d[validos], xs_ref[validos]] = 1

    return bordes_mitad, bordes_guia, x_corte


def houghElipse(bordes_bin, escala=0.15, min_ratio=0.6, paso_b=1.5):
    """
    Transformada de Hough para elipses (Xie & Ji, 2002) sobre bordes binarios.
    Devuelve (xc, yc, a, b, angulo_grados, votos) en coordenadas originales.
    """
    ys, xs = np.nonzero(bordes_bin)
    if xs.size < 10:
        return None

    # Reducir resolución y muestrear puntos de borde para mantener coste acotado
    pts = np.unique(np.column_stack((np.round(xs * escala), np.round(ys * escala))), axis=0)
    if len(pts) > 120:
        pts = pts[np.linspace(0, len(pts) - 1, 120, dtype=int)]

    span = max(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min())
    min_2a, max_2a = max(6.0, span * 0.55), span * 1.15

    px, py = pts[:, 0], pts[:, 1]
    n = len(pts)
    mejor_votos = -1
    mejor_elipse = None

    for i in range(n - 1):
        dist = np.hypot(px[i + 1:] - px[i], py[i + 1:] - py[i])

        for off in np.where((dist >= min_2a) & (dist <= max_2a))[0]:
            j = i + 1 + off
            a = 0.5 * dist[off]
            x0, y0 = 0.5 * (px[i] + px[j]), 0.5 * (py[i] + py[j])
            alpha = np.arctan2(py[j] - py[i], px[j] - px[i])
            ca, sa = np.cos(alpha), np.sin(alpha)

            # Proyección de todos los puntos de borde sobre los ejes candidatos
            rx, ry = px - x0, py - y0
            u = rx * ca + ry * sa
            v = -rx * sa + ry * ca

            u2_a2 = (u * u) / (a * a)
            validos = u2_a2 < 0.99
            if not np.any(validos):
                continue

            # Acumulador 1D para el semieje menor b
            b_vals = np.sqrt((v[validos] ** 2) / (1.0 - u2_a2[validos]))
            b_valid = b_vals[(b_vals >= min_ratio * a) & (b_vals <= a * 1.05)]
            if b_valid.size == 0:
                continue

            counts = np.bincount(np.floor(b_valid / paso_b).astype(np.int32))
            idx_max = int(np.argmax(counts))
            votos = int(counts[idx_max])

            if votos > mejor_votos:
                mejor_votos = votos
                b_est = (idx_max + 0.5) * paso_b
                mejor_elipse = (
                    x0 / escala, y0 / escala,
                    a / escala, b_est / escala,
                    float(np.degrees(alpha)), votos,
                )

    return mejor_elipse


'''
def ajustarHoughSkimage(bordes_bin, escala=0.15, accuracy=1.5, threshold=8, min_ratio=0.6):
    """
    Transformada de Hough para elipses de scikit-image (Xie & Ji, 2002) sobre bordes binarios.
    Proyecta todos los píxeles de borde a una rejilla reducida (sin perder píxeles del contorno
    de 1 px) y filtra elipses degeneradas (min_ratio), devolviendo
    (xc, yc, a, b, angulo_grados_cv2, votos) en coordenadas originales.
    """
    ys_orig, xs_orig = np.nonzero(bordes_bin)
    if xs_orig.size < 10:
        return None

    h, w = bordes_bin.shape
    w_s, h_s = max(1, int(round(w * escala))), max(1, int(round(h * escala)))
    bordes_s = np.zeros((h_s, w_s), dtype=bool)
    xs_s = np.clip(np.round(xs_orig * escala).astype(int), 0, w_s - 1)
    ys_s = np.clip(np.round(ys_orig * escala).astype(int), 0, h_s - 1)
    bordes_s[ys_s, xs_s] = True

    ys, xs = np.nonzero(bordes_s)
    if xs.size < 10:
        return None

    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    min_size = max(4, int(round(span * 0.25)))
    max_size = max(min_size + 1, int(round(span * 0.60)))

    res = hough_ellipse(
        bordes_s, accuracy=accuracy, threshold=threshold,
        min_size=min_size, max_size=max_size,
    )
    if res.size == 0 and threshold > 4:
        res = hough_ellipse(
            bordes_s, accuracy=accuracy, threshold=4,
            min_size=min_size, max_size=max_size,
        )
    if res.size == 0:
        return None

    # Descartar elipses degeneradas (ej. un semieje ~0 que forma una recta)
    a_arr = res["a"]
    b_arr = res["b"]
    eje_max = np.maximum(a_arr, b_arr)
    eje_min = np.minimum(a_arr, b_arr)
    validas = (eje_max > 0) & (eje_min >= min_ratio * eje_max)
    res_val = res[validas] if np.any(validas) else res

    res_val.sort(order="accumulator")
    best = res_val[-1]

    # Escalar de vuelta a coordenadas originales y pasar de convención skimage (fila, col) a cv2.ellipse (x, y)
    xc = float(best["xc"]) / escala
    yc = float(best["yc"]) / escala
    a = float(best["a"]) / escala
    b = float(best["b"]) / escala
    angulo_cv2 = float(np.degrees(best["orientation"]) - 90.0)
    return (xc, yc, a, b, angulo_cv2, int(best["accumulator"]))
'''

def dibujarElipse(imagen, elipse, color, grosor=-1):
    if elipse is None:
        return
    xc, yc, a, b, angulo, _ = elipse
    cv2.ellipse(imagen, (int(round(xc)), int(round(yc))), (max(1, int(round(a))), max(1, int(round(b)))), angulo, 0, 360, color, grosor)


def ajustarHough(cierre_r, cierre_g, usar_mitad_derecha=True):
    """Extrae bordes binarios, usa la mitad limpia como guía y ajusta elipses de Hough."""
    bordes_r = extraerBordesBinarios(cierre_r)
    bordes_g = extraerBordesBinarios(cierre_g)

    bordes_r_mitad, bordes_r_guia, x_corte_r = bordesGuiaMitadLimpia(bordes_r, cierre_r, usar_mitad_derecha)
    bordes_g_mitad, bordes_g_guia, x_corte_g = bordesGuiaMitadLimpia(bordes_g, cierre_g, usar_mitad_derecha)

    elip_disco = houghElipse(bordes_r_guia)
    elip_copa = houghElipse(bordes_g_guia)

    #elip_disco = ajustarHoughSkimage(bordes_r_guia)
    #elip_copa = ajustarHoughSkimage(bordes_g_guia)

    mascara_elip_r = np.zeros_like(cierre_r, dtype=np.uint8)
    mascara_elip_g = np.zeros_like(cierre_g, dtype=np.uint8)
    dibujarElipse(mascara_elip_r, elip_disco, 1, grosor=-1)
    dibujarElipse(mascara_elip_g, elip_copa, 1, grosor=-1)

    return {
        "bordes_r": bordes_r, "bordes_g": bordes_g,
        "bordes_r_mitad": bordes_r_mitad, "bordes_g_mitad": bordes_g_mitad,
        "bordes_r_guia": bordes_r_guia, "bordes_g_guia": bordes_g_guia,
        "x_corte_r": x_corte_r, "x_corte_g": x_corte_g,
        "lado_guia": "derecha" if usar_mitad_derecha else "izquierda",
        "elipse_disco": elip_disco, "elipse_copa": elip_copa,
        "mascara_elip_r": mascara_elip_r, "mascara_elip_g": mascara_elip_g,
    }


# ==============================================================================
# 5. VISUALIZACIÓN (5 VENTANAS DE RESULTADOS PARCIALES)
# ==============================================================================
def finalizarFigura(fig, axes):
    for ax in np.ravel(axes):
        ax.axis("off")
    fig.tight_layout()
    return fig


def combinarMascarasVis(disco, copa):
    """Convierte dos máscaras binarias (disco, copa) a imagen gris (0, 128, 255)."""
    vis = np.zeros_like(disco, dtype=np.uint8)
    vis[disco == 1] = 128
    vis[copa == 1] = 255
    return vis


def anadirLeyenda(ax, etiqueta_disco, etiqueta_copa):
    leyenda = [
        Line2D([0], [0], color=(1, 1, 0), lw=2, label=etiqueta_disco),
        Line2D([0], [0], color=(0, 1, 1), lw=2, label=etiqueta_copa),
        Line2D([0], [0], color=(1, 0, 1), lw=2, label="Ref. Disco"),
        Line2D([0], [0], color=(0, 1, 0), lw=2, label="Ref. Copa"),
    ]
    ax.legend(handles=leyenda, loc="upper right", fontsize=9, framealpha=0.8)


def dibujarPanelFrontera(ax, roi_rgb, pred_roi, gt_roi, metricas_est, titulo, vmax=40.0):
    """Dibuja la frontera GT (blanco) y la frontera predicha coloreada según su error en píxeles."""
    mapa, _, frontera_gt = mapaErrorFrontera(pred_roi, gt_roi)

    # Fondo atenuado para que destaquen las fronteras
    ax.imshow((roi_rgb.astype(np.float32) * 0.45).astype(np.uint8))

    ys_g, xs_g = np.nonzero(frontera_gt)
    if xs_g.size > 0:
        ax.scatter(xs_g, ys_g, c="white", s=3, linewidths=0, label="Frontera GT")

    ys_p, xs_p = np.nonzero(~np.isnan(mapa))
    sc = None
    if xs_p.size > 0:
        sc = ax.scatter(
            xs_p, ys_p, c=mapa[ys_p, xs_p],
            cmap="RdYlGn_r", vmin=0.0, vmax=vmax,
            s=5, linewidths=0, label="Frontera Pred. (error px)",
        )

    tol = metricas_est["tolerancia_px"]
    ax.set_title(
        f"{titulo}\n"
        f"Dice={metricas_est['dice']:.3f} | ASSD={metricas_est['assd_px']:.1f}px | "
        f"HD95={metricas_est['hd95_px']:.1f}px | BF@{tol:.0f}px={metricas_est['bf_score']:.3f}",
        fontsize=10,
    )
    return sc


def crearFiguras(img_rgb, loc, otsu, hough, m_otsu=None, m_hough=None, sigma_gauss=SIGMA_GAUSS):
    """Construye las 6 figuras del flujo completo (incluyendo validación de fronteras)."""
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["bbox"]
    roi_rgb = loc["roi_rgb"]

    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # --- Ventana 1: Original, corrección Gauss FOV y localización de ROI ---
    img_roi_loc = img_rgb.copy()
    cv2.rectangle(img_roi_loc, (x1, y1), (x2, y2), (0, 255, 255), 8)
    cv2.circle(img_roi_loc, (cx, cy), 15, (255, 0, 0), -1)

    fig1, axes1 = plt.subplots(2, 3, figsize=(15, 9), num="Original, corrección Gauss FOV y ROI")
    paneles1 = [
        (img_rgb, "Original (RGB)", None),
        (loc["r"], "Canal R original", "gray"),
        (loc["fondo_r"], f"Fondo estimado (Gauss FOV σ={SIGMA_FONDO})", "gray"),
        (loc["r_corr"], "Canal R corregido (R - fondo + 128)", "gray"),
        (loc["g"], "Canal G original (Copa)", "gray"),
        (img_roi_loc, f"Localización ROI (Gauss σ={sigma_gauss})", None),
    ]
    for ax, (img, titulo, cmap) in zip(axes1.ravel(), paneles1):
        ax.imshow(img, cmap=cmap)
        ax.set_title(titulo)
    finalizarFigura(fig1, axes1)

    # --- Ventana 2: Máscaras Otsu, apertura y cierres en la ROI ---
    fig2, axes2 = plt.subplots(2, 4, figsize=(18, 9), num="Máscaras Otsu, apertura y cierres (ROI)")
    paneles2 = [
        (loc["roi_r"], "ROI - Canal R corregido (Gauss FOV)", None),
        (otsu["mascara_r"], f"Otsu Canal R corr. (umbral={otsu['umbral_r']:.0f})", (0, 1)),
        (otsu["apertura_r"], f"Apertura + clear_border ({TAM_APERTURA}px)", (0, 1)),
        (otsu["cierre_r"], f"Cierre Disco ({TAM_CIERRE}px)", (0, 1)),
        (otsu["roi_g_disco"], "ROI - Canal G (dentro del disco)", None),
        (otsu["mascara_g"], f"Otsu Canal G en disco (umbral={otsu['umbral_g']:.0f})", (0, 1)),
        (otsu["apertura_g"], f"Apertura + clear_border ({TAM_APERTURA}px)", (0, 1)),
        (otsu["cierre_g"], f"Cierre Copa ({TAM_CIERRE}px)", (0, 1)),
    ]
    for ax, (img, titulo, rango) in zip(axes2.ravel(), paneles2):
        kw = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        ax.imshow(img, cmap="gray", **kw)
        ax.set_title(titulo)
    finalizarFigura(fig2, axes2)

    # --- Ventana 3: ROI, máscaras Otsu con cierre y comparación con GT ---
    contornos_pred_r, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_g, _ = cv2.findContours(otsu["cierre_g"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comp_otsu = roi_rgb.copy()
    cv2.drawContours(comp_otsu, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comp_otsu, contornos_gt_copa, -1, (0, 255, 0), 3)
    cv2.drawContours(comp_otsu, contornos_pred_r, -1, (255, 255, 0), 3)
    cv2.drawContours(comp_otsu, contornos_pred_g, -1, (0, 255, 255), 3)

    fig3, axes3 = plt.subplots(1, 4, figsize=(22, 6), num="ROI y comparación")
    axes3[0].imshow(roi_rgb)
    axes3[0].set_title("ROI - Original")
    axes3[1].imshow(otsu["cierre_r"], cmap="gray", vmin=0, vmax=1)
    axes3[1].set_title("ROI - Disco Otsu (Cierre)")
    axes3[2].imshow(otsu["cierre_g"], cmap="gray", vmin=0, vmax=1)
    axes3[2].set_title("ROI - Copa Otsu (Cierre)")
    axes3[3].imshow(comp_otsu)
    axes3[3].set_title("Comparación de bordes (ROI)")
    anadirLeyenda(axes3[3], "Pred. Disco (Otsu R)", "Pred. Copa (Otsu G)")
    finalizarFigura(fig3, axes3)

    # --- Ventana 4: Mitad guía y ajuste de elipses con Hough ---
    lado = hough["lado_guia"]
    cond = ">=" if lado == "derecha" else "<="
    bordes_r_mitad_vis = cv2.cvtColor(hough["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(bordes_r_mitad_vis, (hough["x_corte_r"], 0), (hough["x_corte_r"], bordes_r_mitad_vis.shape[0] - 1), (255, 0, 0), 2)
    bordes_r_vis = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(bordes_r_vis, hough["elipse_disco"], (255, 255, 0), grosor=3)

    bordes_g_mitad_vis = cv2.cvtColor(hough["bordes_g_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(bordes_g_mitad_vis, (hough["x_corte_g"], 0), (hough["x_corte_g"], bordes_g_mitad_vis.shape[0] - 1), (255, 0, 0), 2)
    bordes_g_vis = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(bordes_g_vis, hough["elipse_copa"], (0, 255, 255), grosor=3)

    fig4, axes4 = plt.subplots(2, 3, figsize=(15, 9), num=f"Mitad {lado} guía y Hough Elipses (ROI)")
    paneles4 = [
        (bordes_r_mitad_vis, f"Mitad {lado} Disco (x {cond} {hough['x_corte_r']})", None, None),
        (bordes_r_vis, "Guía simétrica + Hough Elipse (Disco)", None, None),
        (hough["mascara_elip_r"], "Máscara Elipse Hough (Disco)", "gray", (0, 1)),
        (bordes_g_mitad_vis, f"Mitad {lado} Copa (x {cond} {hough['x_corte_g']})", None, None),
        (bordes_g_vis, "Guía simétrica + Hough Elipse (Copa)", None, None),
        (hough["mascara_elip_g"], "Máscara Elipse Hough (Copa)", "gray", (0, 1)),
    ]
    for ax, (img, titulo, cmap, rango) in zip(axes4.ravel(), paneles4):
        kw = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(titulo)
    finalizarFigura(fig4, axes4)

    # --- Ventana 5: Comparación final Hough Elipses vs GT ---
    roi_gt_vis = combinarMascarasVis(loc["roi_gt_disco"], loc["roi_gt_copa"])
    elip_vis = combinarMascarasVis(hough["mascara_elip_r"], hough["mascara_elip_g"])

    comp_elip = roi_rgb.copy()
    cv2.drawContours(comp_elip, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comp_elip, contornos_gt_copa, -1, (0, 255, 0), 3)
    dibujarElipse(comp_elip, hough["elipse_disco"], (255, 255, 0), grosor=3)
    dibujarElipse(comp_elip, hough["elipse_copa"], (0, 255, 255), grosor=3)

    fig5, axes5 = plt.subplots(1, 3, figsize=(18, 6), num="Hough Elipses vs Ground Truth (ROI)")
    axes5[0].imshow(roi_gt_vis, cmap="gray", vmin=0, vmax=255)
    axes5[0].set_title("Ground Truth (Disco gris, Copa blanca)")
    axes5[1].imshow(elip_vis, cmap="gray", vmin=0, vmax=255)
    axes5[1].set_title("Hough Elipses (Disco gris, Copa blanca)")
    axes5[2].imshow(comp_elip)
    axes5[2].set_title("Comparación de bordes: Hough Elipses vs GT")
    anadirLeyenda(axes5[2], "Hough Elipse Disco", "Hough Elipse Copa")
    finalizarFigura(fig5, axes5)

    # --- Ventana 6: Validación enfocada en la frontera de las máscaras (Otsu vs Hough) ---
    fig6 = None
    if m_otsu is not None and m_hough is not None:
        fig6, axes6 = plt.subplots(2, 2, figsize=(14, 12), num="Validación de fronteras (Error en píxeles)")
        paneles6 = [
            (axes6[0, 0], otsu["cierre_r"], loc["roi_gt_disco"], m_otsu["disco"], "Disco — Otsu (Cierre)"),
            (axes6[0, 1], hough["mascara_elip_r"], loc["roi_gt_disco"], m_hough["disco"], "Disco — Hough Elipses"),
            (axes6[1, 0], otsu["cierre_g"], loc["roi_gt_copa"], m_otsu["copa"], "Copa — Otsu (Cierre)"),
            (axes6[1, 1], hough["mascara_elip_g"], loc["roi_gt_copa"], m_hough["copa"], "Copa — Hough Elipses"),
        ]
        sc_ref = None
        for ax, pred_roi, gt_roi, met, titulo in paneles6:
            sc = dibujarPanelFrontera(ax, roi_rgb, pred_roi, gt_roi, met, titulo, vmax=40.0)
            if sc is not None:
                sc_ref = sc
            ax.axis("off")

        fig6.tight_layout(rect=[0, 0, 0.92, 1])
        if sc_ref is not None:
            cbar_ax = fig6.add_axes([0.93, 0.15, 0.02, 0.7])
            cbar = fig6.colorbar(sc_ref, cax=cbar_ax)
            cbar.set_label("Distancia a frontera GT (píxeles)")

    return {
        "1_original_y_canales.png": fig1,
        "2_mascaras_y_cierres.png": fig2,
        "3_roi_y_comparacion.png": fig3,
        "4_bordes_y_hough.png": fig4,
        "5_hough_vs_gt.png": fig5,
        "6_validacion_fronteras.png": fig6,
    }


# ==============================================================================
# 6. FLUJO PRINCIPAL
# ==============================================================================
def imprimirResumen(loc, otsu, hough, m_loc, m_otsu, m_hough):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["bbox"]
    print(f"Centroide (Gauss sigma={SIGMA_GAUSS}): ({cx}, {cy}) | ROI: x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(
        f"Localización vs GT -> Error centroide: {m_loc['error_centroide_px']:.1f} px | "
        f"Cobertura disco en ROI: {100 * m_loc['cobertura_disco_roi']:.1f} %"
    )
    print(f"Corrección iluminación -> Gaussiana normalizada FOV (sigma={SIGMA_FONDO})")
    print(f"Otsu Canal R corr. (Disco, FOV) -> Umbral: {otsu['umbral_r']:.0f}")
    print(f"Otsu Canal G (Copa, en disco)   -> Umbral: {otsu['umbral_g']:.0f}")

    for nombre, elip in [("Disco", hough["elipse_disco"]), ("Copa ", hough["elipse_copa"])]:
        if elip is not None:
            print(f"Hough Elipse  {nombre} -> centro=({elip[0]:.1f}, {elip[1]:.1f}), a={elip[2]:.1f}, b={elip[3]:.1f}, ang={elip[4]:.1f}°, votos={elip[5]}")

    tol = TOLERANCIA_FRONTERA_PX
    print(f"\n--- Métricas de segmentación (Región + Frontera, tol={tol:.0f} px) ---")
    print(f"{'Estructura / Método':<24} {'Dice':>7} {'IoU':>7} {'Prec':>7} {'Sens':>7} {'ASSD':>8} {'HD95':>8} {'HD':>8} {f'BF@{tol:.0f}px':>8}")
    print("-" * 92)
    for est, nombre_est in [("disco", "Disco"), ("copa", "Copa")]:
        for met, nombre_m in [(m_otsu, "Otsu (cierre)"), (m_hough, "Hough Elipses")]:
            m = met[est]
            print(
                f"{f'{nombre_est} - {nombre_m}':<24} "
                f"{m['dice']:7.3f} {m['iou']:7.3f} {m['precision']:7.3f} {m['sensibilidad']:7.3f} "
                f"{m['assd_px']:7.1f}px {m['hd95_px']:7.1f}px {m['hd_px']:7.1f}px {m['bf_score']:7.3f}"
            )

    print("\n--- Ratio Copa-Disco (CDR vertical) ---")
    for met, nombre_m in [(m_otsu, "Otsu (cierre)"), (m_hough, "Hough Elipses")]:
        c = met["cdr"]
        print(
            f"  {nombre_m:<15} -> CDR pred: {c['cdr_pred']:.3f} | CDR GT: {c['cdr_gt']:.3f} | "
            f"Error: {c['error_cdr']:+.3f} (|err|={c['error_abs_cdr']:.3f})"
        )


def redondearSeguro(valor, decimales=4):
    return None if (valor is None or np.isnan(valor)) else round(float(valor), decimales)


def main():
    # 1. Cargar imagen y Ground Truth
    nombre_img, img_rgb, gt_disco, gt_copa = cargarImagenYgt(RUTA_IMAGEN)

    # 2. Paso 1: Corrección de iluminación Gauss FOV + localizar disco y recortar ROI
    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # 3. Paso 2: Segmentación Otsu en 2 etapas dentro de la ROI (apertura + limpiar bordes protegiendo centro + cierre)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
    )

    # 4. Paso 3: Bordes binarios + guía en la mitad limpia + Transformada de Hough (elipses)
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(otsu["cierre_r"], otsu["cierre_g"], usar_mitad_derecha=usar_mitad_derecha)

    # 5. Paso 4: Evaluación cuantitativa (localización, región, frontera y CDR)
    m_loc = evaluarLocalizacion(loc["centro"], loc["bbox"], gt_disco)
    m_otsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
        bbox=loc["bbox"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )
    m_hough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
        bbox=loc["bbox"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )

    # 6. Mostrar resumen por consola y construir figuras
    imprimirResumen(loc, otsu, hough, m_loc, m_otsu, m_hough)
    figuras = crearFiguras(img_rgb, loc, otsu, hough, m_otsu, m_hough, SIGMA_GAUSS)

    # 7. Guardar resultados antes de mostrar las ventanas
    guardarEjecucion(figuras, params={
        "imagen": nombre_img,
        "metodo_tag": METODO_TAG,
        "metodo": "Corrección iluminación Gauss FOV + Otsu 2 etapas + apertura + clear_border + cierre + componentePrincipal + Hough Elipses",
        "mirror_horizontal": MIRROR_HORIZONTAL,
        "lado_guia": hough["lado_guia"],
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "umbral_otsu_r": otsu["umbral_r"],
        "umbral_otsu_g": otsu["umbral_g"],
        "apertura": TAM_APERTURA,
        "cierre": TAM_CIERRE,
        "roi": TAM_ROI,
        "tolerancia_frontera_px": TOLERANCIA_FRONTERA_PX,
        "centroide": loc["centro"],
        "error_centroide_px": redondearSeguro(m_loc["error_centroide_px"], 2),
        "cobertura_disco_roi": redondearSeguro(m_loc["cobertura_disco_roi"], 4),
        "elipse_disco": tuple(round(float(v), 1) for v in hough["elipse_disco"]) if hough["elipse_disco"] else None,
        "elipse_copa": tuple(round(float(v), 1) for v in hough["elipse_copa"]) if hough["elipse_copa"] else None,
        "otsu_disco_dice": redondearSeguro(m_otsu["disco"]["dice"], 4),
        "otsu_disco_assd_px": redondearSeguro(m_otsu["disco"]["assd_px"], 2),
        "otsu_disco_hd95_px": redondearSeguro(m_otsu["disco"]["hd95_px"], 2),
        "otsu_disco_hd_px": redondearSeguro(m_otsu["disco"]["hd_px"], 2),
        "otsu_disco_bf_score": redondearSeguro(m_otsu["disco"]["bf_score"], 4),
        "otsu_copa_dice": redondearSeguro(m_otsu["copa"]["dice"], 4),
        "otsu_copa_assd_px": redondearSeguro(m_otsu["copa"]["assd_px"], 2),
        "otsu_copa_hd95_px": redondearSeguro(m_otsu["copa"]["hd95_px"], 2),
        "otsu_copa_hd_px": redondearSeguro(m_otsu["copa"]["hd_px"], 2),
        "otsu_copa_bf_score": redondearSeguro(m_otsu["copa"]["bf_score"], 4),
        "otsu_cdr_pred": redondearSeguro(m_otsu["cdr"]["cdr_pred"], 4),
        "otsu_cdr_abs_error": redondearSeguro(m_otsu["cdr"]["error_abs_cdr"], 4),
        "hough_disco_dice": redondearSeguro(m_hough["disco"]["dice"], 4),
        "hough_disco_assd_px": redondearSeguro(m_hough["disco"]["assd_px"], 2),
        "hough_disco_hd95_px": redondearSeguro(m_hough["disco"]["hd95_px"], 2),
        "hough_disco_hd_px": redondearSeguro(m_hough["disco"]["hd_px"], 2),
        "hough_disco_bf_score": redondearSeguro(m_hough["disco"]["bf_score"], 4),
        "hough_copa_dice": redondearSeguro(m_hough["copa"]["dice"], 4),
        "hough_copa_assd_px": redondearSeguro(m_hough["copa"]["assd_px"], 2),
        "hough_copa_hd95_px": redondearSeguro(m_hough["copa"]["hd95_px"], 2),
        "hough_copa_hd_px": redondearSeguro(m_hough["copa"]["hd_px"], 2),
        "hough_copa_bf_score": redondearSeguro(m_hough["copa"]["bf_score"], 4),
        "hough_cdr_pred": redondearSeguro(m_hough["cdr"]["cdr_pred"], 4),
        "hough_cdr_gt": redondearSeguro(m_hough["cdr"]["cdr_gt"], 4),
        "hough_cdr_abs_error": redondearSeguro(m_hough["cdr"]["error_abs_cdr"], 4),
    })

    plt.show()


if __name__ == "__main__":
    main()
