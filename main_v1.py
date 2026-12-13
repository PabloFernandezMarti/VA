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
    dibujarElipse,
    envolventeConvexaMascara,
    extraerBordesBinarios,
    guardarEjecucion,
    houghElipse,
    houghElipsePonderadaCentro,
    limpiarBordes,
    preprocesarCanalCopa,
    redondearSeguro,
)
from metricas import clasificarGlaucomaCdr, evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFiguras, imprimirGuiaMetricas, imprimirSeccion, imprimirTabla


# --- Configuración general ---

RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0007.jpg"
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"
CARPETA_SALIDA = "ejecuciones"
ETIQUETA_METODO = "v1_otsu_convex_hull_hough"
UMBRAL_CDR_GLAUCOMA = 0.5100  # Umbral CDR calibrado en dev (Youden) para Variante 1

ESPEJO_HORIZONTAL = False     # Simula un ojo reflejado (disco en el lado opuesto)
SIGMA_GAUSS = 50              # Suavizado para localizar el brillo máximo del disco
SIGMA_FONDO = 150             # Sigma grande para estimar la iluminación de fondo en R
UMBRAL_FOV = 10               # Umbral en canal R para separar la retina del negro exterior
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0  # Tolerancia (px) para el Boundary F1-score (BF-score)

# Parámetros específicos para la copa (Variante 1: Otsu + Convex Hull + Hough)
CANAL_COPA = "GB"                # Canal para la copa: "G", "B" o "GB" (media de G y B)
TAM_CIERRE_VASOS = 60            # Cierre morfológico en grises antes de Otsu para borrar venas (0 = desactivado)
QUITAR_RAMPA_COPA = True         # Resta un plano lineal en el disco para igualar brillo izq-der
USAR_CONVEX_HULL_COPA = True     # Aplica envolvente convexa (Convex Hull) sobre la máscara del 2º Otsu
CONVEX_HULL_SOBRE_APERTURA = True # True = envuelve todos los trozos tras apertura (rescata copas partidas por venas)
ESPEJO_COPA = False              # False = Hough usa el contorno completo de la copa sin reflejar
USAR_HOUGH_CENTRO_COPA = True    # True = usa houghElipsePonderadaCentro; False = usa houghElipse normal
SIGMA_CENTRO_COPA = 0.25         # Anchura del peso por cercanía al centro del disco (en radios de disco)


# --- Paso 1: corrección de iluminación, localización y recorte de ROI ---

def localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, sigma_gauss=SIGMA_GAUSS, tam_roi=TAM_ROI,
                         sigma_fondo=SIGMA_FONDO, umbral_fov=UMBRAL_FOV):
    """Corrige la iluminación del canal R, localiza el disco en (G+R)/2 y recorta la ROI cuadrada."""
    r, g, b = cv2.split(img_rgb)
    gb = (g.astype(np.float32) + b.astype(np.float32)) / 2.0
    gr = (g.astype(np.float32) + r.astype(np.float32)) / 2.0

    # Corregir iluminación de fondo en R completo antes de recortar la ROI
    r_corr, fondo_r, mascara_fov = corregirIluminacionGaussFov(
        r, sigma_fondo=sigma_fondo, umbral_fov=umbral_fov,
    )

    # Localizar el disco como el punto de máximo brillo tras suavizado Gaussiano fuerte
    suavizado = cv2.GaussianBlur(gr, (0, 0), sigmaX=sigma_gauss)
    _, _, _, (cx, cy) = cv2.minMaxLoc(suavizado)

    # Calcular las coordenadas de la ROI manteniéndola dentro de los límites de la imagen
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


# --- Paso 2: segmentación Otsu en 2 etapas (disco + copa anti-sesgo) ---

def segmentarOtsuDosEtapas(roi_r, roi_g, roi_b, tam_apertura=TAM_APERTURA, tam_cierre=TAM_CIERRE,
                           centro_roi=None, roi_fov=None, canal_copa=CANAL_COPA,
                           tam_cierre_vasos=TAM_CIERRE_VASOS, quitar_rampa_copa=QUITAR_RAMPA_COPA,
                           usar_convex_hull_copa=USAR_CONVEX_HULL_COPA,
                           convex_hull_sobre_apertura=CONVEX_HULL_SOBRE_APERTURA):
    """Segmenta primero el disco en canal R corregido y luego la copa dentro del disco."""
    kernel_apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_apertura, tam_apertura))
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre, tam_cierre))
    mascara_valida_r = roi_fov if roi_fov is not None else (roi_r > UMBRAL_FOV)

    # Etapa 1 (Disco): Otsu en R corregido -> apertura -> limpiar bordes -> cierre -> mayor región
    umbral_r = calcularUmbralOtsu(roi_r, mascara_valida_r)
    mascara_r = ((roi_r > umbral_r) & mascara_valida_r).astype(np.uint8)
    apertura_r_sin_limpiar = cv2.morphologyEx(mascara_r, cv2.MORPH_OPEN, kernel_apertura)
    apertura_r = limpiarBordes(apertura_r_sin_limpiar, centro_roi=centro_roi)
    cierre_r_sin_filtrar = cv2.morphologyEx(apertura_r, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_r = componentePrincipal(cierre_r_sin_filtrar)

    # Etapa 2 (Copa): preprocesar canal (sin venas y sin rampa dentro del disco) -> Otsu -> morfología
    prep = preprocesarCanalCopa(
        roi_g, roi_b, cierre_r,
        canal_copa=canal_copa,
        tam_cierre_vasos=tam_cierre_vasos,
        quitar_rampa=quitar_rampa_copa,
    )
    roi_copa_preparada = prep["copa_preparada"]

    umbral_g = calcularUmbralOtsu(roi_copa_preparada, cierre_r == 1)
    mascara_g = ((roi_copa_preparada > umbral_g) & (cierre_r == 1)).astype(np.uint8)
    apertura_g_sin_limpiar = cv2.morphologyEx(mascara_g, cv2.MORPH_OPEN, kernel_apertura)
    apertura_g = limpiarBordes(apertura_g_sin_limpiar, centro_roi=centro_roi)
    cierre_g_sin_filtrar = cv2.morphologyEx(apertura_g, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_g_base = componentePrincipal(cierre_g_sin_filtrar)

    # Variante 1: aplicar envolvente convexa (Convex Hull) recortada al disco para rellenar mordiscos de venas
    if usar_convex_hull_copa:
        base_hull = apertura_g if convex_hull_sobre_apertura else cierre_g_base
        cierre_g = envolventeConvexaMascara(base_hull, mascara_limite=cierre_r)
    else:
        cierre_g = cierre_g_base

    return {
        "umbral_r": umbral_r,
        "mascara_r": mascara_r,
        "apertura_r_sin_limpiar": apertura_r_sin_limpiar,
        "apertura_r": apertura_r,
        "cierre_r_sin_filtrar": cierre_r_sin_filtrar,
        "cierre_r": cierre_r,
        "canal_copa_base": prep["canal_base"],
        "canal_copa_base_disco": prep["canal_base_disco"],
        "canal_copa_sin_vasos": prep["sin_vasos"],
        "canal_copa_sin_vasos_disco": prep["sin_vasos_disco"],
        "plano_en_disco": prep["plano_en_disco"],
        "coefs_rampa": prep["coefs_rampa"],
        "roi_copa_preparada": roi_copa_preparada,
        "umbral_g": umbral_g,
        "mascara_g": mascara_g,
        "apertura_g_sin_limpiar": apertura_g_sin_limpiar,
        "apertura_g": apertura_g,
        "cierre_g_sin_filtrar": cierre_g_sin_filtrar,
        "cierre_g_base": cierre_g_base,
        "cierre_g": cierre_g,
    }


# --- Paso 3: ajuste de elipses con Transformada de Hough ---

def ajustarHough(cierre_r, cierre_g, usar_mitad_derecha=True, espejo_copa=ESPEJO_COPA,
                 usar_hough_centro_copa=USAR_HOUGH_CENTRO_COPA, sigma_centro_copa=SIGMA_CENTRO_COPA):
    """Extrae contornos binarios y ajusta elipses de Hough (guía simétrica en disco; contorno completo en copa)."""
    bordes_r = extraerBordesBinarios(cierre_r)
    bordes_g = extraerBordesBinarios(cierre_g)

    # En el disco usamos solo la mitad limpia (sin haz vascular nasal) reflejada
    bordes_r_mitad, bordes_r_guia, x_corte_r = bordesGuiaMitadLimpia(bordes_r, cierre_r, usar_mitad_derecha)

    # En la copa, por defecto ajustamos al contorno completo para no consolidar el sesgo
    if espejo_copa:
        bordes_g_mitad, bordes_g_guia, x_corte_g = bordesGuiaMitadLimpia(bordes_g, cierre_g, usar_mitad_derecha)
    else:
        bordes_g_mitad = bordes_g.copy()
        bordes_g_guia = bordes_g.copy()
        x_corte_g = None

    elipse_disco = houghElipse(bordes_r_guia)

    # Elegir entre el Hough clásico y el Hough ponderado por cercanía al centro del disco
    if usar_hough_centro_copa and elipse_disco is not None:
        centro_disco = (elipse_disco[0], elipse_disco[1])
        radio_disco = 0.5 * (elipse_disco[2] + elipse_disco[3])
        elipse_copa = houghElipsePonderadaCentro(
            bordes_g_guia, centro_disco, radio_disco, sigma_rel=sigma_centro_copa,
        )
    else:
        elipse_copa = houghElipse(bordes_g_guia)

    mascara_elip_r = np.zeros_like(cierre_r, dtype=np.uint8)
    mascara_elip_g = np.zeros_like(cierre_g, dtype=np.uint8)
    dibujarElipse(mascara_elip_r, elipse_disco, 1, grosor=-1)
    dibujarElipse(mascara_elip_g, elipse_copa, 1, grosor=-1)

    return {
        "bordes_r": bordes_r, "bordes_g": bordes_g,
        "bordes_r_mitad": bordes_r_mitad, "bordes_g_mitad": bordes_g_mitad,
        "bordes_r_guia": bordes_r_guia, "bordes_g_guia": bordes_g_guia,
        "x_corte_r": x_corte_r, "x_corte_g": x_corte_g,
        "espejo_copa": espejo_copa,
        "lado_guia": "derecha" if usar_mitad_derecha else "izquierda",
        "elipse_disco": elipse_disco, "elipse_copa": elipse_copa,
        "mascara_elip_r": mascara_elip_r, "mascara_elip_g": mascara_elip_g,
    }


# --- Resumen por consola y flujo principal ---

def imprimirResumen(nombre_img, loc, otsu, hough, metricas_loc, metricas_otsu, metricas_hough):
    """Muestra por consola un informe estructurado por secciones: operaciones, datos, métricas y guía."""
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]
    pendiente_x, pendiente_y, _ = otsu["coefs_rampa"]

    # 1. Operaciones aplicadas
    imprimirSeccion(f"1. OPERACIONES APLICADAS — Imagen: {nombre_img}")
    print(f"  * Preprocesado global : Espejo horizontal = {ESPEJO_HORIZONTAL} | Corrección fondo R = Gauss FOV (σ={SIGMA_FONDO}, umbral FOV={UMBRAL_FOV})")
    print(f"  * Localización y ROI  : Máximo en (G+R)/2 suavizado (Gauss σ={SIGMA_GAUSS}) | Recorte ROI = {TAM_ROI}×{TAM_ROI} px")
    print(f"  * Segmentación Disco  : Otsu en R corregido (FOV) -> Apertura ({TAM_APERTURA}px) -> limpiarBordes -> Cierre ({TAM_CIERRE}px) -> componentePrincipal")
    print(
        f"  * Preprocesado Copa   : Canal = {CANAL_COPA} | Cierre grises sin venas = {TAM_CIERRE_VASOS}px | "
        f"Quitar rampa lineal = {QUITAR_RAMPA_COPA} | Convex Hull = {USAR_CONVEX_HULL_COPA} "
        f"({'sobre apertura' if CONVEX_HULL_SOBRE_APERTURA else 'sobre cierre'})"
    )
    print(
        f"  * Ajuste Hough        : Disco = mitad {hough['lado_guia']} reflejada | "
        f"Copa = {'mitad reflejada' if ESPEJO_COPA else 'contorno completo'} | "
        f"Peso por centro en Copa = {USAR_HOUGH_CENTRO_COPA} (σ={SIGMA_CENTRO_COPA}·R)"
    )

    # 2. Datos extraídos de la imagen
    imprimirSeccion("2. DATOS EXTRAÍDOS")
    print(f"  * Centroide detectado : ({cx}, {cy}) px")
    print(f"  * Recorte ROI         : x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(f"  * Umbrales Otsu       : Disco (R corr.) = {otsu['umbral_r']:.0f} | Copa ({CANAL_COPA} prep.) = {otsu['umbral_g']:.0f}")
    print(f"  * Plano/rampa en disco: pendiente horizontal dx={pendiente_x:+.3f}/px | vertical dy={pendiente_y:+.3f}/px")
    print("\n  Elipses ajustadas por Transformada de Hough (coordenadas dentro de la ROI):")
    filas_elipses = []
    for nombre, elipse in [("Disco", hough["elipse_disco"]), ("Copa", hough["elipse_copa"])]:
        if elipse is not None:
            filas_elipses.append([
                nombre,
                f"({elipse[0]:.1f}, {elipse[1]:.1f})",
                f"{elipse[2]:.1f} px",
                f"{elipse[3]:.1f} px",
                f"{elipse[4]:.1f}°",
                str(elipse[5]),
            ])
        else:
            filas_elipses.append([nombre, "No detectada", "-", "-", "-", "0"])
    imprimirTabla(
        ["Estructura", "Centro (x, y)", "Semieje a", "Semieje b", "Ángulo", "Votos"],
        filas_elipses,
        alineaciones=["<", ">", ">", ">", ">", ">"],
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
    etiqueta_otsu = "Otsu + Convex Hull" if USAR_CONVEX_HULL_COPA else "Otsu (cierre)"
    filas_seg = []
    for idx_est, (clave_est, nombre_est) in enumerate([("disco", "Disco"), ("copa", "Copa")]):
        if idx_est > 0:
            filas_seg.append(None)  # Línea divisoria entre Disco y Copa
        nombre_etapa = etiqueta_otsu if clave_est == "copa" else "Otsu (cierre)"
        for met, nombre_m in [(metricas_otsu, nombre_etapa), (metricas_hough, "Hough Elipses")]:
            m = met[clave_est]
            filas_seg.append([
                f"{nombre_est} - {nombre_m}",
                f"{m['dice']:.3f}",
                f"{m['iou']:.3f}",
                f"{m['precision']:.3f}",
                f"{m['sensibilidad']:.3f}",
                f"{m['assd_px']:.1f} px",
                f"{m['hd95_px']:.1f} px",
                f"{m['hd_px']:.1f} px",
                f"{m['bf_score']:.3f}",
            ])
    imprimirTabla(
        ["Estructura / Método", "Dice", "IoU", "Prec", "Sens", "ASSD", "HD95", "HD", f"BF@{tol:.0f}px"],
        filas_seg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">", ">", ">"],
    )

    # 4. Métricas de Ratio Copa-Disco (CDR vertical)
    imprimirSeccion("4. MÉTRICAS DE RATIO COPA-DISCO (CDR VERTICAL)")
    filas_cdr = []
    for met, nombre_m in [(metricas_otsu, "Otsu (cierre)"), (metricas_hough, "Hough Elipses")]:
        c = met["cdr"]
        filas_cdr.append([
            nombre_m,
            f"{c['altura_disco_pred']} px (GT: {c['altura_disco_gt']})",
            f"{c['altura_copa_pred']} px (GT: {c['altura_copa_gt']})",
            f"{c['cdr_pred']:.3f}",
            f"{c['cdr_gt']:.3f}",
            f"{c['error_cdr']:+.3f}",
            f"{c['error_abs_cdr']:.3f}",
        ])
    imprimirTabla(
        ["Método", "Altura Disco", "Altura Copa", "CDR Pred.", "CDR GT", "Error", "|Error|"],
        filas_cdr,
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    # 5. Guía explicativa de las métricas
    imprimirGuiaMetricas(tolerancia_px=tol)

    # 6. Resultado diagnóstico final (Ojo sano / Glaucoma)
    cdr_final = metricas_hough["cdr"]["cdr_pred"]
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
    """Ejecuta el flujo completo sobre RUTA_IMAGEN, guarda resultados y muestra las figuras."""
    # 1. Cargar imagen RGB y máscaras Ground Truth
    nombre_img, img_rgb, gt_disco, gt_copa = cargarImagenYgt(
        RUTA_IMAGEN, carpeta_mascaras=CARPETA_MASCARAS, espejo=ESPEJO_HORIZONTAL,
    )

    # 2. Paso 1: corrección de iluminación en R, localización del disco y recorte de ROI
    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # 3. Paso 2: segmentación Otsu en 2 etapas (disco + copa anti-sesgo)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], loc["roi_b"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
        canal_copa=CANAL_COPA,
        tam_cierre_vasos=TAM_CIERRE_VASOS,
        quitar_rampa_copa=QUITAR_RAMPA_COPA,
        usar_convex_hull_copa=USAR_CONVEX_HULL_COPA,
        convex_hull_sobre_apertura=CONVEX_HULL_SOBRE_APERTURA,
    )

    # 4. Paso 3: bordes binarios y ajuste de elipses con Transformada de Hough
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(
        otsu["cierre_r"], otsu["cierre_g"],
        usar_mitad_derecha=usar_mitad_derecha,
        espejo_copa=ESPEJO_COPA,
        usar_hough_centro_copa=USAR_HOUGH_CENTRO_COPA,
        sigma_centro_copa=SIGMA_CENTRO_COPA,
    )

    # 5. Paso 4: evaluación cuantitativa (localización, región, frontera y CDR)
    metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
    metricas_otsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )
    metricas_hough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )

    # 6. Imprimir resumen y construir las 6 figuras de resultados parciales
    imprimirResumen(nombre_img, loc, otsu, hough, metricas_loc, metricas_otsu, metricas_hough)
    config_vis = {
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "tam_roi": TAM_ROI,
        "tam_apertura": TAM_APERTURA,
        "tam_cierre": TAM_CIERRE,
        "canal_copa": CANAL_COPA,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "quitar_rampa_copa": QUITAR_RAMPA_COPA,
        "usar_convex_hull_copa": USAR_CONVEX_HULL_COPA,
    }
    figuras = crearFiguras(img_rgb, loc, otsu, hough, metricas_otsu, metricas_hough, config=config_vis)

    # 7. Guardar figuras y métricas antes de abrir las ventanas interactivas
    guardarEjecucion(figuras, parametros={
        "imagen": nombre_img,
        "metodo_tag": ETIQUETA_METODO,
        "metodo": "Gauss FOV (R) + Otsu Disco + Preprocesado Copa (canal/sin vasos/sin rampa) + Otsu Copa + Hough Elipses",
        "espejo_horizontal": ESPEJO_HORIZONTAL,
        "lado_guia": hough["lado_guia"],
        "canal_copa": CANAL_COPA,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "quitar_rampa_copa": QUITAR_RAMPA_COPA,
        "usar_convex_hull_copa": USAR_CONVEX_HULL_COPA,
        "convex_hull_sobre_apertura": CONVEX_HULL_SOBRE_APERTURA,
        "espejo_copa": ESPEJO_COPA,
        "usar_hough_centro_copa": USAR_HOUGH_CENTRO_COPA,
        "sigma_centro_copa": SIGMA_CENTRO_COPA,
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "umbral_otsu_r": otsu["umbral_r"],
        "umbral_otsu_g": otsu["umbral_g"],
        "apertura": TAM_APERTURA,
        "cierre": TAM_CIERRE,
        "roi": TAM_ROI,
        "tolerancia_frontera_px": TOLERANCIA_FRONTERA_PX,
        "centroide": loc["centro"],
        "error_centroide_px": redondearSeguro(metricas_loc["error_centroide_px"], 2),
        "cobertura_disco_roi": redondearSeguro(metricas_loc["cobertura_disco_roi"], 4),
        "elipse_disco": tuple(round(float(v), 1) for v in hough["elipse_disco"]) if hough["elipse_disco"] else None,
        "elipse_copa": tuple(round(float(v), 1) for v in hough["elipse_copa"]) if hough["elipse_copa"] else None,
        "otsu_disco_dice": redondearSeguro(metricas_otsu["disco"]["dice"], 4),
        "otsu_disco_assd_px": redondearSeguro(metricas_otsu["disco"]["assd_px"], 2),
        "otsu_disco_hd95_px": redondearSeguro(metricas_otsu["disco"]["hd95_px"], 2),
        "otsu_disco_hd_px": redondearSeguro(metricas_otsu["disco"]["hd_px"], 2),
        "otsu_disco_bf_score": redondearSeguro(metricas_otsu["disco"]["bf_score"], 4),
        "otsu_copa_dice": redondearSeguro(metricas_otsu["copa"]["dice"], 4),
        "otsu_copa_assd_px": redondearSeguro(metricas_otsu["copa"]["assd_px"], 2),
        "otsu_copa_hd95_px": redondearSeguro(metricas_otsu["copa"]["hd95_px"], 2),
        "otsu_copa_hd_px": redondearSeguro(metricas_otsu["copa"]["hd_px"], 2),
        "otsu_copa_bf_score": redondearSeguro(metricas_otsu["copa"]["bf_score"], 4),
        "otsu_cdr_pred": redondearSeguro(metricas_otsu["cdr"]["cdr_pred"], 4),
        "otsu_cdr_abs_error": redondearSeguro(metricas_otsu["cdr"]["error_abs_cdr"], 4),
        "hough_disco_dice": redondearSeguro(metricas_hough["disco"]["dice"], 4),
        "hough_disco_assd_px": redondearSeguro(metricas_hough["disco"]["assd_px"], 2),
        "hough_disco_hd95_px": redondearSeguro(metricas_hough["disco"]["hd95_px"], 2),
        "hough_disco_hd_px": redondearSeguro(metricas_hough["disco"]["hd_px"], 2),
        "hough_disco_bf_score": redondearSeguro(metricas_hough["disco"]["bf_score"], 4),
        "hough_copa_dice": redondearSeguro(metricas_hough["copa"]["dice"], 4),
        "hough_copa_assd_px": redondearSeguro(metricas_hough["copa"]["assd_px"], 2),
        "hough_copa_hd95_px": redondearSeguro(metricas_hough["copa"]["hd95_px"], 2),
        "hough_copa_hd_px": redondearSeguro(metricas_hough["copa"]["hd_px"], 2),
        "hough_copa_bf_score": redondearSeguro(metricas_hough["copa"]["bf_score"], 4),
        "hough_cdr_pred": redondearSeguro(metricas_hough["cdr"]["cdr_pred"], 4),
        "hough_cdr_gt": redondearSeguro(metricas_hough["cdr"]["cdr_gt"], 4),
        "hough_cdr_abs_error": redondearSeguro(metricas_hough["cdr"]["error_abs_cdr"], 4),
        "umbral_cdr_glaucoma": UMBRAL_CDR_GLAUCOMA,
        "diagnostico_pred": clasificarGlaucomaCdr(metricas_hough["cdr"]["cdr_pred"], UMBRAL_CDR_GLAUCOMA)[1],
    }, carpeta_base=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
