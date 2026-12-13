import cv2
import numpy as np
import matplotlib.pyplot as plt

from auxiliares import (
    bordesGuiaMitadLimpia,
    calcularUmbralOtsu,
    cargarEtiquetasIndice,
    cargarImagenYgt,
    componentePrincipal,
    corregirIluminacionGaussFov,
    detectarCopaPerfilesRadiales,
    dibujarElipse,
    extraerBordesBinarios,
    guardarEjecucion,
    houghElipse,
    limpiarBordes,
    redondearSeguro,
)
from metricas import clasificarGlaucomaCdr, evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFigurasV2, imprimirGuiaMetricas, imprimirSeccion, imprimirTabla


# --- Configuración general (Variante 2: Copa por Perfiles Radiales RGB) ---

RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0007.jpg"
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"
CARPETA_SALIDA = "ejecuciones"
ETIQUETA_METODO = "v2_copa_perfiles_radiales_rgb"
UMBRAL_CDR_GLAUCOMA = 0.5681  # Umbral CDR calibrado en dev (índice de Youden) para Variante 2

ESPEJO_HORIZONTAL = False     # Simula un ojo reflejado (disco en el lado opuesto)
SIGMA_GAUSS = 50              # Suavizado para localizar el brillo máximo del disco
SIGMA_FONDO = 150             # Sigma grande para estimar la iluminación de fondo en R
UMBRAL_FOV = 10               # Umbral en canal R para separar la retina del negro exterior
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0  # Tolerancia (px) para el Boundary F1-score (BF-score)

# Parámetros específicos de la Variante 2 (detección de copa por perfiles radiales RGB)
NUM_RADIOS_COPA = 9           # Número de radios en la mitad limpia hacia el centro del ojo
ANGULO_MAX_RADIOS = 80        # Rango angular [-80°, +80°] para evitar las arcadas vasculares en ±90°
TAM_CIERRE_1D_RADIO = 11      # Cierre morfológico 1D en cada radio para tapar valles de venas
FRACCION_SALTO_RIM = 0.30     # Fracción sobre la meseta estable del rim donde despega la copa


# --- Paso 1: corrección de iluminación, localización y recorte de ROI (sin cambios) ---

def localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, sigma_gauss=SIGMA_GAUSS, tam_roi=TAM_ROI,
                         sigma_fondo=SIGMA_FONDO, umbral_fov=UMBRAL_FOV):
    """Corrige la iluminación del canal R, localiza el disco en (G+R)/2 y recorta la ROI cuadrada."""
    r, g, b = cv2.split(img_rgb)
    gb = (g.astype(np.float32) + b.astype(np.float32)) / 2.0
    gr = (g.astype(np.float32) + r.astype(np.float32)) / 2.0

    r_corr, fondo_r, mascara_fov = corregirIluminacionGaussFov(
        r, sigma_fondo=sigma_fondo, umbral_fov=umbral_fov,
    )

    suavizado = cv2.GaussianBlur(gr, (0, 0), sigmaX=sigma_gauss)
    _, _, _, (cx, cy) = cv2.minMaxLoc(suavizado)

    alto, ancho = img_rgb.shape[:2]
    mitad = tam_roi // 2
    x1 = max(0, min(cx - mitad, ancho - tam_roi))
    y1 = max(0, min(cy - mitad, alto - tam_roi))
    x2 = min(ancho, x1 + tam_roi)
    y2 = min(alto, y1 + tam_roi)

    return {
        "r": r, "g": g, "b": b, "gb": gb, "gr": gr,
        "suavizado": suavizado,
        "fondo_r": fondo_r,
        "r_corr": r_corr,
        "mascara_fov": mascara_fov,
        "centro": (cx, cy),
        "caja_roi": (x1, y1, x2, y2),
        "roi_rgb": img_rgb[y1:y2, x1:x2],
        "roi_r_orig": r[y1:y2, x1:x2],
        "roi_r": r_corr[y1:y2, x1:x2],
        "roi_fov": mascara_fov[y1:y2, x1:x2],
        "roi_g": g[y1:y2, x1:x2],
        "roi_b": b[y1:y2, x1:x2],
        "roi_gt_disco": gt_disco[y1:y2, x1:x2],
        "roi_gt_copa": gt_copa[y1:y2, x1:x2],
        "centro_roi": (cx - x1, cy - y1),
    }


# --- Paso 2: segmentación y ajuste Hough del DISCO (sin cambios) ---

def segmentarYajustarDisco(roi_r, tam_apertura=TAM_APERTURA, tam_cierre=TAM_CIERRE,
                           centro_roi=None, roi_fov=None, usar_mitad_derecha=True):
    """Segmenta el disco en canal R corregido y ajusta su elipse con Hough en la mitad limpia."""
    kernel_apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_apertura, tam_apertura))
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre, tam_cierre))
    mascara_valida_r = roi_fov if roi_fov is not None else (roi_r > UMBRAL_FOV)

    # Otsu en R corregido + limpieza morfológica + mayor componente conexa
    umbral_r = calcularUmbralOtsu(roi_r, mascara_valida_r)
    mascara_r = ((roi_r > umbral_r) & mascara_valida_r).astype(np.uint8)
    apertura_r_sin_limpiar = cv2.morphologyEx(mascara_r, cv2.MORPH_OPEN, kernel_apertura)
    apertura_r = limpiarBordes(apertura_r_sin_limpiar, centro_roi=centro_roi)
    cierre_r_sin_filtrar = cv2.morphologyEx(apertura_r, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_r = componentePrincipal(cierre_r_sin_filtrar)

    # Ajuste de elipse del disco reflejando su mitad limpia (sin haz vascular nasal)
    bordes_r = extraerBordesBinarios(cierre_r)
    bordes_r_mitad, bordes_r_guia, x_corte_r = bordesGuiaMitadLimpia(bordes_r, cierre_r, usar_mitad_derecha)
    elipse_disco = houghElipse(bordes_r_guia)

    mascara_elip_r = np.zeros_like(cierre_r, dtype=np.uint8)
    dibujarElipse(mascara_elip_r, elipse_disco, 1, grosor=-1)

    otsu_disco = {
        "umbral_r": umbral_r,
        "mascara_r": mascara_r,
        "apertura_r_sin_limpiar": apertura_r_sin_limpiar,
        "apertura_r": apertura_r,
        "cierre_r_sin_filtrar": cierre_r_sin_filtrar,
        "cierre_r": cierre_r,
    }
    hough_disco = {
        "bordes_r": bordes_r,
        "bordes_r_mitad": bordes_r_mitad,
        "bordes_r_guia": bordes_r_guia,
        "x_corte_r": x_corte_r,
        "lado_guia": "derecha" if usar_mitad_derecha else "izquierda",
        "elipse_disco": elipse_disco,
        "mascara_elip_r": mascara_elip_r,
    }
    return otsu_disco, hough_disco


# --- Paso 3: detección de COPA por perfiles radiales RGB (Variante 2) ---

def detectarCopaV2(roi_rgb, hough_disco, usar_mitad_derecha=True,
                   num_radios=NUM_RADIOS_COPA, angulo_max=ANGULO_MAX_RADIOS,
                   tam_cierre_1d=TAM_CIERRE_1D_RADIO, fraccion_salto=FRACCION_SALTO_RIM):
    """Centra la copa en el disco y estima su tamaño leyendo perfiles RGB desde el rim hacia el centro."""
    return detectarCopaPerfilesRadiales(
        roi_rgb,
        hough_disco["mascara_elip_r"],
        hough_disco["elipse_disco"],
        usar_mitad_derecha=usar_mitad_derecha,
        num_radios=num_radios,
        angulo_max=angulo_max,
        tam_cierre_1d=tam_cierre_1d,
        fraccion_salto=fraccion_salto,
    )


# --- Resumen por consola y flujo principal ---

def imprimirResumenV2(nombre_img, loc, otsu_disco, hough_disco, copa_radial,
                      metricas_loc, metricas_otsu_disco, metricas_final):
    """Muestra por consola el informe estructurado de la Variante 2 (Perfiles Radiales RGB)."""
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]

    # 1. Operaciones aplicadas
    imprimirSeccion(f"1. OPERACIONES APLICADAS (VARIANTE 2 — PERFILES RGB) — Imagen: {nombre_img}")
    print(f"  * Preprocesado global : Espejo horizontal = {ESPEJO_HORIZONTAL} | Corrección fondo R = Gauss FOV (σ={SIGMA_FONDO}, umbral FOV={UMBRAL_FOV})")
    print(f"  * Localización y ROI  : Máximo en (G+R)/2 suavizado (Gauss σ={SIGMA_GAUSS}) | Recorte ROI = {TAM_ROI}×{TAM_ROI} px")
    print(f"  * Segmentación Disco  : Otsu R corr. -> Apertura ({TAM_APERTURA}px) -> limpiarBordes -> Cierre ({TAM_CIERRE}px) -> comp. principal -> Hough mitad {hough_disco['lado_guia']}")
    print(
        f"  * Detección Copa (V2) : Centro = centro de elipse_disco | {NUM_RADIOS_COPA} radios en mitad {copa_radial['lado_radios']} "
        f"(±{ANGULO_MAX_RADIOS}°) | Cierre 1D venas = {TAM_CIERRE_1D_RADIO} | Salto desde rim = {FRACCION_SALTO_RIM:.2f}"
    )

    # 2. Datos extraídos
    imprimirSeccion("2. DATOS EXTRAÍDOS")
    print(f"  * Centroide detectado : ({cx}, {cy}) px | Recorte ROI: x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(f"  * Umbral Otsu Disco   : {otsu_disco['umbral_r']:.0f}")
    print(
        f"  * Ratio copa / disco  : mediana = {copa_radial['ratio_mediana']:.3f} | "
        f"media = {copa_radial['ratio_media']:.3f} ({len(copa_radial['perfiles'])} radios válidos)"
    )

    print("\n  Elipses resultantes (coordenadas dentro de la ROI):")
    filas_elipses = []
    for nombre, elipse in [("Disco (Hough)", hough_disco["elipse_disco"]), ("Copa (Radial RGB)", copa_radial["elipse_copa"])]:
        if elipse is not None:
            filas_elipses.append([
                nombre,
                f"({elipse[0]:.1f}, {elipse[1]:.1f})",
                f"{elipse[2]:.1f} px",
                f"{elipse[3]:.1f} px",
                f"{elipse[4]:.1f}°",
            ])
        else:
            filas_elipses.append([nombre, "No detectada", "-", "-", "-"])
    imprimirTabla(
        ["Estructura", "Centro (x, y)", "Semieje a", "Semieje b", "Ángulo"],
        filas_elipses,
        alineaciones=["<", ">", ">", ">", ">"],
    )

    if copa_radial["perfiles"]:
        print("\n  Detalle por radio muestreado en la mitad limpia:")
        filas_radios = []
        for p in copa_radial["perfiles"]:
            filas_radios.append([
                f"{p['angulo_deg']:+.0f}°",
                f"{p['radio_disco']:.1f} px",
                f"{p['nivel_rim']:.1f}",
                f"{p['nivel_copa']:.1f}",
                f"{p['umbral']:.1f}",
                f"{p['radio_rel']:.3f}",
            ])
        imprimirTabla(
            ["Ángulo", "Radio Disco", "Nivel Rim (GB)", "Pico Copa (GB)", "Umbral", "r_copa / R_disco"],
            filas_radios,
            alineaciones=[">", ">", ">", ">", ">", ">"],
        )

    # 3. Métricas de localización y segmentación
    tol = TOLERANCIA_FRONTERA_PX
    imprimirSeccion(f"3. MÉTRICAS DE LOCALIZACIÓN Y SEGMENTACIÓN (tolerancia frontera = {tol:.0f} px)")
    estado_roi = "Sí (100 %)" if metricas_loc["disco_completo_en_roi"] else "No (parcial)"
    imprimirTabla(
        ["Error centroide", "Cobertura disco en ROI", "Disco completo en ROI"],
        [[
            f"{metricas_loc['error_centroide_px']:.1f} px",
            f"{100 * metricas_loc['cobertura_disco_roi']:.1f} %",
            estado_roi,
        ]],
        alineaciones=[">", ">", "^"],
    )

    print()
    filas_seg = [
        [
            "Disco - Otsu (cierre)",
            f"{metricas_otsu_disco['disco']['dice']:.3f}",
            f"{metricas_otsu_disco['disco']['iou']:.3f}",
            f"{metricas_otsu_disco['disco']['precision']:.3f}",
            f"{metricas_otsu_disco['disco']['sensibilidad']:.3f}",
            f"{metricas_otsu_disco['disco']['assd_px']:.1f} px",
            f"{metricas_otsu_disco['disco']['hd95_px']:.1f} px",
            f"{metricas_otsu_disco['disco']['hd_px']:.1f} px",
            f"{metricas_otsu_disco['disco']['bf_score']:.3f}",
        ],
        [
            "Disco - Hough Elipses",
            f"{metricas_final['disco']['dice']:.3f}",
            f"{metricas_final['disco']['iou']:.3f}",
            f"{metricas_final['disco']['precision']:.3f}",
            f"{metricas_final['disco']['sensibilidad']:.3f}",
            f"{metricas_final['disco']['assd_px']:.1f} px",
            f"{metricas_final['disco']['hd95_px']:.1f} px",
            f"{metricas_final['disco']['hd_px']:.1f} px",
            f"{metricas_final['disco']['bf_score']:.3f}",
        ],
        None,
        [
            "Copa - Perfiles RGB (V2)",
            f"{metricas_final['copa']['dice']:.3f}",
            f"{metricas_final['copa']['iou']:.3f}",
            f"{metricas_final['copa']['precision']:.3f}",
            f"{metricas_final['copa']['sensibilidad']:.3f}",
            f"{metricas_final['copa']['assd_px']:.1f} px",
            f"{metricas_final['copa']['hd95_px']:.1f} px",
            f"{metricas_final['copa']['hd_px']:.1f} px",
            f"{metricas_final['copa']['bf_score']:.3f}",
        ],
    ]
    imprimirTabla(
        ["Estructura / Método", "Dice", "IoU", "Prec", "Sens", "ASSD", "HD95", "HD", f"BF@{tol:.0f}px"],
        filas_seg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">", ">", ">"],
    )

    # 4. Métricas CDR
    imprimirSeccion("4. MÉTRICAS DE RATIO COPA-DISCO (CDR VERTICAL)")
    c = metricas_final["cdr"]
    imprimirTabla(
        ["Método", "Altura Disco", "Altura Copa", "CDR Pred.", "CDR GT", "Error", "|Error|"],
        [[
            "Disco Hough + Copa RGB",
            f"{c['altura_disco_pred']} px (GT: {c['altura_disco_gt']})",
            f"{c['altura_copa_pred']} px (GT: {c['altura_copa_gt']})",
            f"{c['cdr_pred']:.3f}",
            f"{c['cdr_gt']:.3f}",
            f"{c['error_cdr']:+.3f}",
            f"{c['error_abs_cdr']:.3f}",
        ]],
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    # 5. Guía explicativa
    imprimirGuiaMetricas(tolerancia_px=tol)

    # 6. Resultado diagnóstico final (Ojo sano / Glaucoma)
    cdr_final = metricas_final["cdr"]["cdr_pred"]
    _, diag_pred = clasificarGlaucomaCdr(cdr_final, UMBRAL_CDR_GLAUCOMA)
    etiquetas = cargarEtiquetasIndice(RUTA_INDEX)
    info_gt = etiquetas.get(nombre_img)
    imprimirSeccion("RESULTADO DE LA EJECUCIÓN (DIAGNÓSTICO POR CDR)")
    print(f"  * Imagen                : {nombre_img}")
    print(f"  * CDR vertical predicho : {cdr_final:.3f} (umbral Youden = {UMBRAL_CDR_GLAUCOMA:.4f})")
    print(f"  * Predicción del sistema: {diag_pred.upper()}")
    if info_gt is not None:
        etiqueta_real = "Glaucoma" if info_gt["label"] == 1 else "Ojo sano"
        estado = "ACIERTO" if diag_pred == etiqueta_real else "ERROR"
        print(f"  * Etiqueta real (GT)    : {etiqueta_real} [{estado}]")


def main():
    """Ejecuta la Variante 2 sobre RUTA_IMAGEN, guarda figuras/métricas y abre las ventanas."""
    # 1. Cargar imagen RGB y máscaras Ground Truth
    nombre_img, img_rgb, gt_disco, gt_copa = cargarImagenYgt(
        RUTA_IMAGEN, carpeta_mascaras=CARPETA_MASCARAS, espejo=ESPEJO_HORIZONTAL,
    )

    # 2. Paso 1: corrección de iluminación en R, localización del disco y recorte de ROI
    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # 3. Paso 2: segmentación y ajuste Hough del disco (idéntico a V1)
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    otsu_disco, hough_disco = segmentarYajustarDisco(
        loc["roi_r"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
        usar_mitad_derecha=usar_mitad_derecha,
    )

    # 4. Paso 3: detección de la copa mediante perfiles radiales RGB en la mitad limpia
    copa_radial = detectarCopaV2(
        loc["roi_rgb"], hough_disco,
        usar_mitad_derecha=usar_mitad_derecha,
        num_radios=NUM_RADIOS_COPA,
        angulo_max=ANGULO_MAX_RADIOS,
        tam_cierre_1d=TAM_CIERRE_1D_RADIO,
        fraccion_salto=FRACCION_SALTO_RIM,
    )

    # 5. Paso 4: evaluación cuantitativa
    metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
    metricas_otsu_disco = evaluarSegmentacion(
        otsu_disco["cierre_r"], copa_radial["mascara_copa"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )
    metricas_final = evaluarSegmentacion(
        hough_disco["mascara_elip_r"], copa_radial["mascara_copa"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )

    # 6. Resumen por consola y construcción de las 5 figuras (incluyendo perfiles RGB)
    imprimirResumenV2(
        nombre_img, loc, otsu_disco, hough_disco, copa_radial,
        metricas_loc, metricas_otsu_disco, metricas_final,
    )
    config_vis = {
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "tam_roi": TAM_ROI,
        "tam_apertura": TAM_APERTURA,
        "tam_cierre": TAM_CIERRE,
        "tam_cierre_1d": TAM_CIERRE_1D_RADIO,
    }
    figuras = crearFigurasV2(
        img_rgb, loc, otsu_disco, hough_disco, copa_radial,
        metricas_otsu_disco=metricas_otsu_disco, metricas_final=metricas_final,
        config=config_vis,
    )

    # 7. Guardar figuras y métricas antes de abrir las ventanas
    guardarEjecucion(figuras, parametros={
        "imagen": nombre_img,
        "metodo_tag": ETIQUETA_METODO,
        "metodo": "Gauss FOV (R) + Otsu/Hough Disco + Copa por Perfiles Radiales RGB en mitad limpia (V2)",
        "espejo_horizontal": ESPEJO_HORIZONTAL,
        "lado_radios": copa_radial["lado_radios"],
        "num_radios_copa": NUM_RADIOS_COPA,
        "angulo_max_radios": ANGULO_MAX_RADIOS,
        "tam_cierre_1d_radio": TAM_CIERRE_1D_RADIO,
        "fraccion_salto_rim": FRACCION_SALTO_RIM,
        "ratio_copa_mediana": redondearSeguro(copa_radial["ratio_mediana"], 4),
        "ratio_copa_media": redondearSeguro(copa_radial["ratio_media"], 4),
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "umbral_otsu_r": otsu_disco["umbral_r"],
        "centroide": loc["centro"],
        "error_centroide_px": redondearSeguro(metricas_loc["error_centroide_px"], 2),
        "cobertura_disco_roi": redondearSeguro(metricas_loc["cobertura_disco_roi"], 4),
        "elipse_disco": tuple(round(float(v), 1) for v in hough_disco["elipse_disco"]) if hough_disco["elipse_disco"] else None,
        "elipse_copa": tuple(round(float(v), 1) for v in copa_radial["elipse_copa"]) if copa_radial["elipse_copa"] else None,
        "disco_dice": redondearSeguro(metricas_final["disco"]["dice"], 4),
        "disco_assd_px": redondearSeguro(metricas_final["disco"]["assd_px"], 2),
        "disco_hd95_px": redondearSeguro(metricas_final["disco"]["hd95_px"], 2),
        "copa_dice": redondearSeguro(metricas_final["copa"]["dice"], 4),
        "copa_assd_px": redondearSeguro(metricas_final["copa"]["assd_px"], 2),
        "copa_hd95_px": redondearSeguro(metricas_final["copa"]["hd95_px"], 2),
        "copa_bf_score": redondearSeguro(metricas_final["copa"]["bf_score"], 4),
        "cdr_pred": redondearSeguro(metricas_final["cdr"]["cdr_pred"], 4),
        "cdr_gt": redondearSeguro(metricas_final["cdr"]["cdr_gt"], 4),
        "cdr_abs_error": redondearSeguro(metricas_final["cdr"]["error_abs_cdr"], 4),
        "umbral_cdr_glaucoma": UMBRAL_CDR_GLAUCOMA,
        "diagnostico_pred": clasificarGlaucomaCdr(metricas_final["cdr"]["cdr_pred"], UMBRAL_CDR_GLAUCOMA)[1],
    }, carpeta_base=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
