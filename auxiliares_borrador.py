import os
import cv2
import numpy as np


# ==============================================================================
# 1. CARGA DE DATOS, GUARDADO Y UTILIDADES GENERALES
# ==============================================================================
def cargarImagenYgt(ruta_imagen, carpeta_masks, mirror=False):
    """Carga la imagen RGB y las máscaras binarias de Ground Truth (con mirror horizontal opcional)."""
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    nombre_img = os.path.splitext(os.path.basename(ruta_imagen))[0]
    ruta_gt = os.path.join(carpeta_masks, f"{nombre_img}.png")
    gt = cv2.imread(ruta_gt, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"No se pudo cargar la máscara Ground Truth: {ruta_gt}")

    gt_disco = (gt >= 1).astype(np.uint8)
    gt_copa = (gt == 2).astype(np.uint8)

    if mirror:
        img_rgb = cv2.flip(img_rgb, 1)
        gt_disco = cv2.flip(gt_disco, 1)
        gt_copa = cv2.flip(gt_copa, 1)

    return nombre_img, img_rgb, gt_disco, gt_copa


def guardarEjecucion(figuras, params=None, carpeta_base="ejecuciones"):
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


def redondearSeguro(valor, decimales=4):
    return None if (valor is None or np.isnan(valor)) else round(float(valor), decimales)


# ==============================================================================
# 2. CORRECCIÓN DE ILUMINACIÓN (CANAL R, FOV)
# ==============================================================================
def corregirIluminacionGaussFov(canal_r, sigma_fondo=150, umbral_fov=10):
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


# ==============================================================================
# 3. UMBRALIZACIÓN OTSU Y LIMPIEZA MORFOLÓGICA
# ==============================================================================
def calcularUmbralOtsu(imagen, mascara_valida):
    """Calcula el umbral de Otsu restringido a los píxeles donde mascara_valida es True."""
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


# ==============================================================================
# 4. PREPROCESADO ANTI-SESGO PARA LA COPA (CANAL, VASOS Y RAMPA LINEAL)
# ==============================================================================
def seleccionarCanalCopa(roi_g, roi_b, canal_copa="GB"):
    """
    Devuelve el canal de intensidad usado para segmentar la copa:
      - "G": canal verde original.
      - "B": canal azul (el rim naranja absorbe azul y destaca más la palidez blanca de la copa).
      - "GB": media (G + B) / 2 (equilibrio entre señal del verde y menor sesgo temporal del azul).
    """
    modo = canal_copa.upper()
    if modo == "G":
        return roi_g.copy()
    if modo == "B":
        return roi_b.copy()
    if modo == "GB":
        return np.round((roi_g.astype(np.float32) + roi_b.astype(np.float32)) * 0.5).astype(np.uint8)
    raise ValueError(f"CANAL_COPA no válido: {canal_copa!r}. Usa 'G', 'B' o 'GB'.")


def borrarVasosGrises(canal_u8, tam_cierre_vasos=25):
    """
    Aplica un cierre morfológico en escala de grises ANTES de Otsu.
    Borra las líneas oscuras estrechas (vasos sanguíneos) rellenándolas con el brillo
    del tejido vecino para que no bajen artificialmente el umbral de Otsu ni se coman
    el borde nasal de la copa.
    """
    if tam_cierre_vasos is None or tam_cierre_vasos <= 0:
        return canal_u8.copy()
    kernel_vasos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre_vasos, tam_cierre_vasos))
    return cv2.morphologyEx(canal_u8, cv2.MORPH_CLOSE, kernel_vasos)


def quitarRampaEnMascara(canal_u8, mascara_bin):
    """
    Ajusta un plano inclinado a*(x - xc) + b*(y - yc) + c por mínimos cuadrados sobre
    los píxeles de mascara_bin (el disco) y resta la parte inclinada a*(x - xc) + b*(y - yc).
    Así se elimina la rampa de brillo izquierda-derecha (nasal-temporal) dentro del disco
    y ambos lados compiten en igualdad de condiciones al aplicar Otsu.

    Devuelve:
      - salida: imagen uint8 corregida y reescalada a [0, 255] dentro del disco.
      - plano_en_disco: array float32 con los valores del plano ajustado dentro del disco (NaN fuera).
      - coefs: tupla (a, b, c) del plano ajustado.
    """
    mascara = mascara_bin > 0
    ys, xs = np.nonzero(mascara)
    plano_en_disco = np.full(canal_u8.shape, np.nan, dtype=np.float32)

    if xs.size < 10:
        return canal_u8 * mascara_bin, plano_en_disco, (0.0, 0.0, 0.0)

    xc, yc = float(xs.mean()), float(ys.mean())
    matriz = np.column_stack([xs - xc, ys - yc, np.ones_like(xs, dtype=np.float32)])
    valores = canal_u8[mascara].astype(np.float32)
    coef, _, _, _ = np.linalg.lstsq(matriz, valores, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])

    grid_y, grid_x = np.mgrid[0:canal_u8.shape[0], 0:canal_u8.shape[1]]
    rampa = a * (grid_x - xc) + b * (grid_y - yc)
    plano_en_disco[mascara] = (rampa + c)[mascara]

    corregida = canal_u8.astype(np.float32) - rampa

    # Reescalar dentro del disco a [0, 255] para que Otsu trabaje con todo el rango dinámico
    min_val = float(corregida[mascara].min())
    max_val = float(corregida[mascara].max())
    if max_val - min_val < 1e-3:
        return canal_u8 * mascara_bin, plano_en_disco, (a, b, c)

    salida = np.zeros_like(canal_u8, dtype=np.uint8)
    salida[mascara] = np.clip(
        np.round((corregida[mascara] - min_val) / (max_val - min_val) * 255.0),
        0, 255,
    ).astype(np.uint8)
    return salida, plano_en_disco, (a, b, c)


def preprocesarCanalCopa(roi_g, roi_b, mascara_disco, canal_copa="GB",
                         tam_cierre_vasos=25, quitar_rampa=True):
    """
    Preprocesa la imagen de entrada para la Etapa 2 (copa) y devuelve todos los pasos intermedios:
      1. Selección de canal (G, B o GB).
      2. Cierre morfológico en grises para borrar vasos antes de Otsu.
      3. Ajuste y sustracción del plano/rampa de brillo dentro del disco (opcional).
    """
    canal_base = seleccionarCanalCopa(roi_g, roi_b, canal_copa=canal_copa)
    canal_base_disco = canal_base * mascara_disco

    sin_vasos = borrarVasosGrises(canal_base, tam_cierre_vasos=tam_cierre_vasos)
    sin_vasos_disco = sin_vasos * mascara_disco

    sin_rampa, plano_en_disco, rampa_coefs = quitarRampaEnMascara(sin_vasos, mascara_disco)
    copa_prep = sin_rampa if quitar_rampa else sin_vasos_disco

    return {
        "canal_base": canal_base,
        "canal_base_disco": canal_base_disco,
        "sin_vasos": sin_vasos,
        "sin_vasos_disco": sin_vasos_disco,
        "plano_en_disco": plano_en_disco,
        "rampa_coefs": rampa_coefs,
        "copa_prep": copa_prep,
    }


# ==============================================================================
# 5. BORDES BINARIOS Y TRANSFORMADA DE HOUGH (ELIPSES)
# ==============================================================================
def extraerBordesBinarios(mascara_bin):
    """Extrae el contorno interior (1 píxel) mediante resta morfológica A - (A ⊖ B)."""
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


def dibujarElipse(imagen, elipse, color, grosor=-1):
    """Dibuja una elipse (xc, yc, a, b, angulo, votos) sobre la imagen dada."""
    if elipse is None:
        return
    xc, yc, a, b, angulo, _ = elipse
    cv2.ellipse(
        imagen,
        (int(round(xc)), int(round(yc))),
        (max(1, int(round(a))), max(1, int(round(b)))),
        angulo, 0, 360, color, grosor,
    )
