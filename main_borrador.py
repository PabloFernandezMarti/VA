import cv2
import numpy as np
import matplotlib.pyplot as plt

from auxiliares_borrador import (
    bordesGuiaMitadLimpia,
    calcularUmbralOtsu,
    cargarImagenYgt,
    componentePrincipal,
    corregirIluminacionGaussFov,
    dibujarElipse,
    extraerBordesBinarios,
    guardarEjecucion,
    houghElipse,
    limpiarBordes,
    preprocesarCanalCopa,
    redondearSeguro,
)
from metricas import evaluarLocalizacion, evaluarSegmentacion
from visualizacion_borrador import crearFiguras


# ==============================================================================
# CONFIGURACIÓN GENERAL
# ==============================================================================
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/n0013.jpg"
CARPETA_MASKS = "./VA_P2_Public_Dataset/Masks"
CARPETA_SALIDA = "ejecuciones"
METODO_TAG = "borrador_copa_sin_sesgo"

MIRROR_HORIZONTAL = False  # Simula un ojo reflejado (disco en el lado opuesto)
SIGMA_GAUSS = 50
SIGMA_FONDO = 150          # Sigma grande para estimar la iluminación de fondo (baja frecuencia)
UMBRAL_FOV = 10            # Umbral en canal R para separar la retina del fondo negro exterior
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0  # Tolerancia (px) para el Boundary F1-score (BF-score)

# --- Parámetros específicos para corregir el sesgo de la COPA ---
CANAL_COPA = "GB"          # Canal para segmentar la copa: "G", "B" o "GB" (media de G y B)
TAM_CIERRE_VASOS = 25      # Cierre morfológico en grises ANTES de Otsu para borrar venas (0 = desactivado)
QUITAR_RAMPA_COPA = True   # Resta un plano lineal dentro del disco para igualar brillo izq-der
ESPEJO_COPA = False        # False = Hough usa el contorno completo de la copa (sin reflejar por x_corte_g)


# ==============================================================================
# PASO 1: CORRECCIÓN DE ILUMINACIÓN, LOCALIZACIÓN Y RECORTE DE ROI
# ==============================================================================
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
        "suavizado": suavizado,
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
        "roi_b": b[y1:y2, x1:x2],
        "roi_gt_disco": gt_disco[y1:y2, x1:x2],
        "roi_gt_copa": gt_copa[y1:y2, x1:x2],
        "centro_roi": (cx - x1, cy - y1),
    }


# ==============================================================================
# PASO 2: SEGMENTACIÓN OTSU EN 2 ETAPAS (DISCO + COPA ANTI-SESGO)
# ==============================================================================
def segmentarOtsuDosEtapas(roi_r, roi_g, roi_b, tam_apertura=TAM_APERTURA, tam_cierre=TAM_CIERRE,
                           centro_roi=None, roi_fov=None, canal_copa=CANAL_COPA,
                           tam_cierre_vasos=TAM_CIERRE_VASOS, quitar_rampa_copa=QUITAR_RAMPA_COPA):
    """Segmenta el disco (canal R corregido) y la copa (preprocesada dentro del disco) con Otsu."""
    kernel_apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_apertura, tam_apertura))
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre, tam_cierre))

    mascara_valida_r = roi_fov if roi_fov is not None else (roi_r > UMBRAL_FOV)

    # Etapa 1: Otsu en canal R corregido (FOV) + apertura + limpiar bordes + cierre + componente principal -> Disco.
    umbral_r = calcularUmbralOtsu(roi_r, mascara_valida_r)
    mascara_r = ((roi_r > umbral_r) & mascara_valida_r).astype(np.uint8)
    apertura_r_raw = cv2.morphologyEx(mascara_r, cv2.MORPH_OPEN, kernel_apertura)
    apertura_r = limpiarBordes(apertura_r_raw, centro_roi=centro_roi)
    cierre_r_raw = cv2.morphologyEx(apertura_r, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_r = componentePrincipal(cierre_r_raw)

    # Etapa 2: Preprocesado de copa (canal + borrar vasos en grises + quitar rampa en disco) + Otsu -> Copa.
    prep = preprocesarCanalCopa(
        roi_g, roi_b, cierre_r,
        canal_copa=canal_copa,
        tam_cierre_vasos=tam_cierre_vasos,
        quitar_rampa=quitar_rampa_copa,
    )
    roi_copa_prep = prep["copa_prep"]

    umbral_g = calcularUmbralOtsu(roi_copa_prep, cierre_r == 1)
    mascara_g = ((roi_copa_prep > umbral_g) & (cierre_r == 1)).astype(np.uint8)
    apertura_g_raw = cv2.morphologyEx(mascara_g, cv2.MORPH_OPEN, kernel_apertura)
    apertura_g = limpiarBordes(apertura_g_raw, centro_roi=centro_roi)
    cierre_g_raw = cv2.morphologyEx(apertura_g, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_g = componentePrincipal(cierre_g_raw)

    return {
        "umbral_r": umbral_r,
        "mascara_r": mascara_r,
        "apertura_r_raw": apertura_r_raw,
        "apertura_r": apertura_r,
        "cierre_r_raw": cierre_r_raw,
        "cierre_r": cierre_r,
        "canal_copa_base": prep["canal_base"],
        "canal_copa_base_disco": prep["canal_base_disco"],
        "canal_copa_sin_vasos": prep["sin_vasos"],
        "canal_copa_sin_vasos_disco": prep["sin_vasos_disco"],
        "plano_en_disco": prep["plano_en_disco"],
        "rampa_coefs": prep["rampa_coefs"],
        "roi_copa_prep": roi_copa_prep,
        "umbral_g": umbral_g,
        "mascara_g": mascara_g,
        "apertura_g_raw": apertura_g_raw,
        "apertura_g": apertura_g,
        "cierre_g_raw": cierre_g_raw,
        "cierre_g": cierre_g,
    }


# ==============================================================================
# PASO 3: AJUSTE DE ELIPSES CON TRANSFORMADA DE HOUGH
# ==============================================================================
def ajustarHough(cierre_r, cierre_g, usar_mitad_derecha=True, espejo_copa=ESPEJO_COPA):
    """
    Extrae bordes binarios y ajusta elipses de Hough:
      - Disco: mantiene la guía simétrica con la mitad limpia.
      - Copa: si espejo_copa=False, usa el contorno completo sin reflejar.
    """
    bordes_r = extraerBordesBinarios(cierre_r)
    bordes_g = extraerBordesBinarios(cierre_g)

    bordes_r_mitad, bordes_r_guia, x_corte_r = bordesGuiaMitadLimpia(bordes_r, cierre_r, usar_mitad_derecha)

    if espejo_copa:
        bordes_g_mitad, bordes_g_guia, x_corte_g = bordesGuiaMitadLimpia(bordes_g, cierre_g, usar_mitad_derecha)
    else:
        bordes_g_mitad = bordes_g.copy()
        bordes_g_guia = bordes_g.copy()
        x_corte_g = None

    elip_disco = houghElipse(bordes_r_guia)
    elip_copa = houghElipse(bordes_g_guia)

    mascara_elip_r = np.zeros_like(cierre_r, dtype=np.uint8)
    mascara_elip_g = np.zeros_like(cierre_g, dtype=np.uint8)
    dibujarElipse(mascara_elip_r, elip_disco, 1, grosor=-1)
    dibujarElipse(mascara_elip_g, elip_copa, 1, grosor=-1)

    return {
        "bordes_r": bordes_r, "bordes_g": bordes_g,
        "bordes_r_mitad": bordes_r_mitad, "bordes_g_mitad": bordes_g_mitad,
        "bordes_r_guia": bordes_r_guia, "bordes_g_guia": bordes_g_guia,
        "x_corte_r": x_corte_r, "x_corte_g": x_corte_g,
        "espejo_copa": espejo_copa,
        "lado_guia": "derecha" if usar_mitad_derecha else "izquierda",
        "elipse_disco": elip_disco, "elipse_copa": elip_copa,
        "mascara_elip_r": mascara_elip_r, "mascara_elip_g": mascara_elip_g,
    }


# ==============================================================================
# RESUMEN POR CONSOLA Y FLUJO PRINCIPAL
# ==============================================================================
def imprimirResumen(loc, otsu, hough, m_loc, m_otsu, m_hough):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["bbox"]
    a_pend, b_pend, _ = otsu["rampa_coefs"]

    print(f"Centroide (Gauss sigma={SIGMA_GAUSS}): ({cx}, {cy}) | ROI: x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(
        f"Localización vs GT -> Error centroide: {m_loc['error_centroide_px']:.1f} px | "
        f"Cobertura disco en ROI: {100 * m_loc['cobertura_disco_roi']:.1f} %"
    )
    print(f"Corrección iluminación -> Gaussiana normalizada FOV (sigma={SIGMA_FONDO})")
    print(f"Otsu Canal R corr. (Disco, FOV) -> Umbral: {otsu['umbral_r']:.0f}")
    print(
        f"Otsu Copa ({CANAL_COPA}, cierre_vasos={TAM_CIERRE_VASOS}, "
        f"quitar_rampa={QUITAR_RAMPA_COPA} [dx={a_pend:+.3f}, dy={b_pend:+.3f}], "
        f"espejo_copa={ESPEJO_COPA}) -> Umbral: {otsu['umbral_g']:.0f}"
    )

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


def main():
    # 1. Cargar imagen y Ground Truth
    nombre_img, img_rgb, gt_disco, gt_copa = cargarImagenYgt(
        RUTA_IMAGEN, carpeta_masks=CARPETA_MASKS, mirror=MIRROR_HORIZONTAL,
    )

    # 2. Paso 1: Corrección de iluminación Gauss FOV + localizar disco y recortar ROI
    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # 3. Paso 2: Segmentación Otsu en 2 etapas (con preprocesado anti-sesgo en la copa)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], loc["roi_b"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
        canal_copa=CANAL_COPA,
        tam_cierre_vasos=TAM_CIERRE_VASOS,
        quitar_rampa_copa=QUITAR_RAMPA_COPA,
    )

    # 4. Paso 3: Bordes binarios + Transformada de Hough (espejo solo en disco, contorno completo en copa)
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(
        otsu["cierre_r"], otsu["cierre_g"],
        usar_mitad_derecha=usar_mitad_derecha,
        espejo_copa=ESPEJO_COPA,
    )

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

    # 6. Mostrar resumen por consola y construir todas las figuras
    imprimirResumen(loc, otsu, hough, m_loc, m_otsu, m_hough)
    cfg_vis = {
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "tam_roi": TAM_ROI,
        "tam_apertura": TAM_APERTURA,
        "tam_cierre": TAM_CIERRE,
        "canal_copa": CANAL_COPA,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "quitar_rampa_copa": QUITAR_RAMPA_COPA,
    }
    figuras = crearFiguras(img_rgb, loc, otsu, hough, m_otsu, m_hough, cfg=cfg_vis)

    # 7. Guardar resultados antes de mostrar las ventanas
    guardarEjecucion(figuras, params={
        "imagen": nombre_img,
        "metodo_tag": METODO_TAG,
        "metodo": "Gauss FOV (R) + Otsu Disco + Preprocesado Copa (canal/sin vasos/sin rampa) + Otsu Copa + Hough Elipses",
        "mirror_horizontal": MIRROR_HORIZONTAL,
        "lado_guia": hough["lado_guia"],
        "canal_copa": CANAL_COPA,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "quitar_rampa_copa": QUITAR_RAMPA_COPA,
        "espejo_copa": ESPEJO_COPA,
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
    }, carpeta_base=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
