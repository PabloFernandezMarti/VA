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
    localizarDiscoDogFov,
    preprocesarCanalCopa,
    redondearSeguro,
)
from metricas import clasificarGlaucomaCdr, evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFiguras, imprimirSeccion, imprimirTabla


# Configuracion general de la Variante 1 (Otsu + Convex Hull + Hough)
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0007.jpg"
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"
CARPETA_SALIDA = "ejecuciones"
ETIQUETA_METODO = "v1_otsu_convex_hull_hough"
UMBRAL_CDR_GLAUCOMA = 0.5100

ESPEJO_HORIZONTAL = False
SIGMA_GAUSS = 50
SIGMA_FONDO = 150
UMBRAL_FOV = 10
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0

# Parametros especificos para la segmentacion de la copa en V1
CANAL_COPA = "GB"
TAM_CIERRE_VASOS = 60
QUITAR_RAMPA_COPA = True
USAR_CONVEX_HULL_COPA = True
CONVEX_HULL_SOBRE_APERTURA = True
ESPEJO_COPA = False
USAR_HOUGH_CENTRO_COPA = True
SIGMA_CENTRO_COPA = 0.25


'''Corrige la iluminacion en el canal R, localiza el disco por DoG y recorta la ROI cuadrada.'''
def localizarYrecortarRoi(imgRgb, gtDisco, gtCopa, sigmaGauss=SIGMA_GAUSS, tamRoi=TAM_ROI,
                         sigmaFondo=SIGMA_FONDO, umbralFov=UMBRAL_FOV):
    canalR, canalG, canalB = cv2.split(imgRgb)
    canalGb = (canalG.astype(np.float32) + canalB.astype(np.float32)) / 2.0
    canalGr = (canalG.astype(np.float32) + canalR.astype(np.float32)) / 2.0

    # Quitamos el fondo de iluminacion sobre el canal R completo antes de recortar
    rCorr, fondoR, mascaraFov = corregirIluminacionGaussFov(
        canalR, sigmaFondo=sigmaFondo, umbralFov=umbralFov,
    )

    # Buscamos el disco usando Diferencia de Gaussianas para descartar reflejos amplios
    (cx, cy), suavizado = localizarDiscoDogFov(
        canalGr, mascaraFov, sigmaDisco=sigmaGauss, sigmaFondo=sigmaFondo,
    )

    # Ajustamos las coordenadas del recorte para no salirnos de los limites de la imagen
    alto, ancho = imgRgb.shape[:2]
    mitad = tamRoi // 2
    x1 = max(0, min(cx - mitad, ancho - tamRoi))
    y1 = max(0, min(cy - mitad, alto - tamRoi))
    x2 = min(ancho, x1 + tamRoi)
    y2 = min(alto, y1 + tamRoi)

    return {
        "r": canalR, "g": canalG, "b": canalB, "gb": canalGb, "gr": canalGr,
        "suavizado": suavizado,
        "fondo_r": fondoR,
        "r_corr": rCorr,
        "mascara_fov": mascaraFov,
        "centro": (cx, cy),
        "caja_roi": (x1, y1, x2, y2),
        "roi_rgb": imgRgb[y1:y2, x1:x2],
        "roi_r_orig": canalR[y1:y2, x1:x2],
        "roi_r": rCorr[y1:y2, x1:x2],
        "roi_fov": mascaraFov[y1:y2, x1:x2],
        "roi_g": canalG[y1:y2, x1:x2],
        "roi_b": canalB[y1:y2, x1:x2],
        "roi_gt_disco": gtDisco[y1:y2, x1:x2],
        "roi_gt_copa": gtCopa[y1:y2, x1:x2],
        "centro_roi": (cx - x1, cy - y1),
    }


'''Segmenta primero el disco en el canal R corregido y despues la copa dentro de ese disco.'''
def segmentarOtsuDosEtapas(roiR, roiG, roiB, tamApertura=TAM_APERTURA, tamCierre=TAM_CIERRE,
                           centroRoi=None, roiFov=None, canalCopa=CANAL_COPA,
                           tamCierreVasos=TAM_CIERRE_VASOS, quitarRampaCopa=QUITAR_RAMPA_COPA,
                           usarConvexHullCopa=USAR_CONVEX_HULL_COPA,
                           convexHullSobreApertura=CONVEX_HULL_SOBRE_APERTURA):
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamApertura, tamApertura))
    kernelCierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamCierre, tamCierre))
    mascaraValidaR = roiFov if roiFov is not None else (roiR > UMBRAL_FOV)

    # Etapa 1 (Disco): Otsu -> apertura -> limpiar bordes -> cierre -> componente principal
    umbralR = calcularUmbralOtsu(roiR, mascaraValidaR)
    mascaraR = ((roiR > umbralR) & mascaraValidaR).astype(np.uint8)
    aperturaRSinLimpiar = cv2.morphologyEx(mascaraR, cv2.MORPH_OPEN, kernelApertura)
    aperturaR = limpiarBordes(aperturaRSinLimpiar, centroRoi=centroRoi)
    cierreRSinFiltrar = cv2.morphologyEx(aperturaR, cv2.MORPH_CLOSE, kernelCierre)
    cierreR = componentePrincipal(cierreRSinFiltrar)

    # Etapa 2 (Copa): borramos vasos y quitamos la rampa de brillo dentro del disco antes de Otsu
    prep = preprocesarCanalCopa(
        roiG, roiB, cierreR,
        canalCopa=canalCopa,
        tamCierreVasos=tamCierreVasos,
        quitarRampa=quitarRampaCopa,
    )
    roiCopaPreparada = prep["copa_preparada"]

    umbralG = calcularUmbralOtsu(roiCopaPreparada, cierreR == 1)
    mascaraG = ((roiCopaPreparada > umbralG) & (cierreR == 1)).astype(np.uint8)
    aperturaGSinLimpiar = cv2.morphologyEx(mascaraG, cv2.MORPH_OPEN, kernelApertura)
    aperturaG = limpiarBordes(aperturaGSinLimpiar, centroRoi=centroRoi)
    cierreGSinFiltrar = cv2.morphologyEx(aperturaG, cv2.MORPH_CLOSE, kernelCierre)
    cierreGBase = componentePrincipal(cierreGSinFiltrar)

    # Aplicamos envolvente convexa recortada al disco para rellenar mordiscos de venas
    if usarConvexHullCopa:
        baseHull = aperturaG if convexHullSobreApertura else cierreGBase
        cierreG = envolventeConvexaMascara(baseHull, mascaraLimite=cierreR)
    else:
        cierreG = cierreGBase

    return {
        "umbral_r": umbralR,
        "mascara_r": mascaraR,
        "apertura_r_sin_limpiar": aperturaRSinLimpiar,
        "apertura_r": aperturaR,
        "cierre_r_sin_filtrar": cierreRSinFiltrar,
        "cierre_r": cierreR,
        "canal_copa_base": prep["canal_base"],
        "canal_copa_base_disco": prep["canal_base_disco"],
        "canal_copa_sin_vasos": prep["sin_vasos"],
        "canal_copa_sin_vasos_disco": prep["sin_vasos_disco"],
        "plano_en_disco": prep["plano_en_disco"],
        "coefs_rampa": prep["coefs_rampa"],
        "roi_copa_preparada": roiCopaPreparada,
        "umbral_g": umbralG,
        "mascara_g": mascaraG,
        "apertura_g_sin_limpiar": aperturaGSinLimpiar,
        "apertura_g": aperturaG,
        "cierre_g_sin_filtrar": cierreGSinFiltrar,
        "cierre_g_base": cierreGBase,
        "cierre_g": cierreG,
    }


'''Extrae bordes binarios y ajusta elipses por Hough para disco (guia simetrica) y copa.'''
def ajustarHough(cierreR, cierreG, usarMitadDerecha=True, espejoCopa=ESPEJO_COPA,
                 usarHoughCentroCopa=USAR_HOUGH_CENTRO_COPA, sigmaCentroCopa=SIGMA_CENTRO_COPA):
    bordesR = extraerBordesBinarios(cierreR)
    bordesG = extraerBordesBinarios(cierreG)

    # Para el disco reflejamos solo la mitad orientada al centro del ojo (menos afectada por vasos)
    bordesRMitad, bordesRGuia, xCorteR = bordesGuiaMitadLimpia(bordesR, cierreR, usarMitadDerecha)

    # Para la copa usamos el contorno completo para no consolidar desplazamientos laterales
    if espejoCopa:
        bordesGMitad, bordesGGuia, xCorteG = bordesGuiaMitadLimpia(bordesG, cierreG, usarMitadDerecha)
    else:
        bordesGMitad = bordesG.copy()
        bordesGGuia = bordesG.copy()
        xCorteG = None

    elipseDisco = houghElipse(bordesRGuia)

    # En la copa ponderamos los votos segun la cercania al centro del disco
    if usarHoughCentroCopa and elipseDisco is not None:
        centroDisco = (elipseDisco[0], elipseDisco[1])
        radioDisco = 0.5 * (elipseDisco[2] + elipseDisco[3])
        elipseCopa = houghElipsePonderadaCentro(
            bordesGGuia, centroDisco, radioDisco, sigmaRel=sigmaCentroCopa,
        )
    else:
        elipseCopa = houghElipse(bordesGGuia)

    mascaraElipR = np.zeros_like(cierreR, dtype=np.uint8)
    mascaraElipG = np.zeros_like(cierreG, dtype=np.uint8)
    dibujarElipse(mascaraElipR, elipseDisco, 1, grosor=-1)
    dibujarElipse(mascaraElipG, elipseCopa, 1, grosor=-1)

    return {
        "bordes_r": bordesR, "bordes_g": bordesG,
        "bordes_r_mitad": bordesRMitad, "bordes_g_mitad": bordesGMitad,
        "bordes_r_guia": bordesRGuia, "bordes_g_guia": bordesGGuia,
        "x_corte_r": xCorteR, "x_corte_g": xCorteG,
        "espejo_copa": espejoCopa,
        "lado_guia": "derecha" if usarMitadDerecha else "izquierda",
        "elipse_disco": elipseDisco, "elipse_copa": elipseCopa,
        "mascara_elip_r": mascaraElipR, "mascara_elip_g": mascaraElipG,
    }


'''Imprime por consola el resumen de parametros, datos extraidos, metricas y diagnostico.'''
def imprimirResumen(nombreImg, loc, otsu, hough, metricasLoc, metricasOtsu, metricasHough):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]
    pendienteX, pendienteY, _ = otsu["coefs_rampa"]

    imprimirSeccion(f"1. OPERACIONES APLICADAS - Imagen: {nombreImg}")
    print(f"  * Preprocesado global : Espejo horizontal = {ESPEJO_HORIZONTAL} | Correccion fondo R = Gauss FOV (sigma={SIGMA_FONDO}, umbral FOV={UMBRAL_FOV})")
    print(f"  * Localizacion y ROI  : Maximo DoG en (G+R)/2 (sigma={SIGMA_GAUSS}-{SIGMA_FONDO}) | Recorte ROI = {TAM_ROI}x{TAM_ROI} px")
    print(f"  * Segmentacion Disco  : Otsu en R corregido (FOV) -> Apertura ({TAM_APERTURA}px) -> limpiarBordes -> Cierre ({TAM_CIERRE}px) -> componentePrincipal")
    print(
        f"  * Preprocesado Copa   : Canal = {CANAL_COPA} | Cierre grises sin venas = {TAM_CIERRE_VASOS}px | "
        f"Quitar rampa lineal = {QUITAR_RAMPA_COPA} | Convex Hull = {USAR_CONVEX_HULL_COPA} "
        f"({'sobre apertura' if CONVEX_HULL_SOBRE_APERTURA else 'sobre cierre'})"
    )
    print(
        f"  * Ajuste Hough        : Disco = mitad {hough['lado_guia']} reflejada | "
        f"Copa = {'mitad reflejada' if ESPEJO_COPA else 'contorno completo'} | "
        f"Peso por centro en Copa = {USAR_HOUGH_CENTRO_COPA} (sigma={SIGMA_CENTRO_COPA}*R)"
    )

    imprimirSeccion("2. DATOS EXTRAIDOS")
    print(f"  * Centroide detectado : ({cx}, {cy}) px")
    print(f"  * Recorte ROI         : x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(f"  * Umbrales Otsu       : Disco (R corr.) = {otsu['umbral_r']:.0f} | Copa ({CANAL_COPA} prep.) = {otsu['umbral_g']:.0f}")
    print(f"  * Plano/rampa en disco: pendiente horizontal dx={pendienteX:+.3f}/px | vertical dy={pendienteY:+.3f}/px")
    print("\n  Elipses ajustadas por Transformada de Hough (coordenadas dentro de la ROI):")
    filasElipses = []
    for nombre, elipse in [("Disco", hough["elipse_disco"]), ("Copa", hough["elipse_copa"])]:
        if elipse is not None:
            filasElipses.append([
                nombre,
                f"({elipse[0]:.1f}, {elipse[1]:.1f})",
                f"{elipse[2]:.1f} px",
                f"{elipse[3]:.1f} px",
                f"{elipse[4]:.1f} grados",
                str(elipse[5]),
            ])
        else:
            filasElipses.append([nombre, "No detectada", "-", "-", "-", "0"])
    imprimirTabla(
        ["Estructura", "Centro (x, y)", "Semieje a", "Semieje b", "Angulo", "Votos"],
        filasElipses,
        alineaciones=["<", ">", ">", ">", ">", ">"],
    )

    tol = TOLERANCIA_FRONTERA_PX
    imprimirSeccion(f"3. METRICAS DE LOCALIZACION Y SEGMENTACION (tolerancia frontera = {tol:.0f} px)")
    estadoRoi = "Si (100 %)" if metricasLoc["disco_completo_en_roi"] else "No (parcial)"
    imprimirTabla(
        ["Error centroide", "Cobertura disco en ROI", "Disco completo en ROI"],
        [[
            f"{metricasLoc['error_centroide_px']:.1f} px",
            f"{100 * metricasLoc['cobertura_disco_roi']:.1f} %",
            estadoRoi,
        ]],
        alineaciones=[">", ">", "^"],
    )

    print()
    etiquetaOtsu = "Otsu + Convex Hull" if USAR_CONVEX_HULL_COPA else "Otsu (cierre)"
    filasSeg = []
    for idxEst, (claveEst, nombreEst) in enumerate([("disco", "Disco"), ("copa", "Copa")]):
        if idxEst > 0:
            filasSeg.append(None)
        nombreEtapa = etiquetaOtsu if claveEst == "copa" else "Otsu (cierre)"
        for met, nombreM in [(metricasOtsu, nombreEtapa), (metricasHough, "Hough Elipses")]:
            m = met[claveEst]
            filasSeg.append([
                f"{nombreEst} - {nombreM}",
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
        ["Estructura / Metodo", "Dice", "IoU", "Prec", "Sens", "ASSD", "HD95", "HD", f"BF@{tol:.0f}px"],
        filasSeg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">", ">", ">"],
    )

    imprimirSeccion("4. METRICAS DE RATIO COPA-DISCO (CDR VERTICAL)")
    filasCdr = []
    for met, nombreM in [(metricasOtsu, "Otsu (cierre)"), (metricasHough, "Hough Elipses")]:
        c = met["cdr"]
        filasCdr.append([
            nombreM,
            f"{c['altura_disco_pred']} px (GT: {c['altura_disco_gt']})",
            f"{c['altura_copa_pred']} px (GT: {c['altura_copa_gt']})",
            f"{c['cdr_pred']:.3f}",
            f"{c['cdr_gt']:.3f}",
            f"{c['error_cdr']:+.3f}",
            f"{c['error_abs_cdr']:.3f}",
        ])
    imprimirTabla(
        ["Metodo", "Altura Disco", "Altura Copa", "CDR Pred.", "CDR GT", "Error", "|Error|"],
        filasCdr,
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    # Clasificacion diagnostica final comparando el CDR obtenido con el umbral de Youden
    cdrFinal = metricasHough["cdr"]["cdr_pred"]
    _, diagPred = clasificarGlaucomaCdr(cdrFinal, UMBRAL_CDR_GLAUCOMA)
    etiquetas = cargarEtiquetasIndice(RUTA_INDEX)
    infoGt = etiquetas.get(nombreImg)
    imprimirSeccion("RESULTADO DE LA EJECUCION (DIAGNOSTICO POR CDR)")
    print(f"  * Imagen                : {nombreImg}")
    print(f"  * CDR vertical predicho : {cdrFinal:.3f} (umbral Youden = {UMBRAL_CDR_GLAUCOMA:.4f})")
    print(f"  * Prediccion del sistema: {diagPred.upper()}")
    if infoGt is not None:
        etiquetaReal = "Glaucoma" if infoGt["label"] == 1 else "Ojo sano"
        estado = "ACIERTO" if diagPred == etiquetaReal else "ERROR"
        print(f"  * Etiqueta real (GT)    : {etiquetaReal} [{estado}]")


'''Ejecuta el flujo completo de la Variante 1 sobre RUTA_IMAGEN y guarda las figuras.'''
def main():
    nombreImg, imgRgb, gtDisco, gtCopa = cargarImagenYgt(
        RUTA_IMAGEN, carpetaMascaras=CARPETA_MASCARAS, espejo=ESPEJO_HORIZONTAL,
    )

    # Paso 1: correccion de fondo, localizacion DoG y recorte de ROI
    loc = localizarYrecortarRoi(imgRgb, gtDisco, gtCopa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # Paso 2: segmentacion en dos etapas (disco + copa preprocesada)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], loc["roi_b"], TAM_APERTURA, TAM_CIERRE,
        centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
        canalCopa=CANAL_COPA,
        tamCierreVasos=TAM_CIERRE_VASOS,
        quitarRampaCopa=QUITAR_RAMPA_COPA,
        usarConvexHullCopa=USAR_CONVEX_HULL_COPA,
        convexHullSobreApertura=CONVEX_HULL_SOBRE_APERTURA,
    )

    # Paso 3: extraccion de contornos y ajuste de elipses por Hough
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)
    hough = ajustarHough(
        otsu["cierre_r"], otsu["cierre_g"],
        usarMitadDerecha=usarMitadDerecha,
        espejoCopa=ESPEJO_COPA,
        usarHoughCentroCopa=USAR_HOUGH_CENTRO_COPA,
        sigmaCentroCopa=SIGMA_CENTRO_COPA,
    )

    # Paso 4: evaluacion cuantitativa frente al Ground Truth
    metricasLoc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gtDisco)
    metricasOtsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gtDisco, gtCopa,
        cajaRoi=loc["caja_roi"], toleranciaPx=TOLERANCIA_FRONTERA_PX,
    )
    metricasHough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gtDisco, gtCopa,
        cajaRoi=loc["caja_roi"], toleranciaPx=TOLERANCIA_FRONTERA_PX,
    )

    imprimirResumen(nombreImg, loc, otsu, hough, metricasLoc, metricasOtsu, metricasHough)
    configVis = {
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
    figuras = crearFiguras(imgRgb, loc, otsu, hough, metricasOtsu, metricasHough, config=configVis)

    guardarEjecucion(figuras, parametros={
        "imagen": nombreImg,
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
        "error_centroide_px": redondearSeguro(metricasLoc["error_centroide_px"], 2),
        "cobertura_disco_roi": redondearSeguro(metricasLoc["cobertura_disco_roi"], 4),
        "elipse_disco": tuple(round(float(v), 1) for v in hough["elipse_disco"]) if hough["elipse_disco"] else None,
        "elipse_copa": tuple(round(float(v), 1) for v in hough["elipse_copa"]) if hough["elipse_copa"] else None,
        "otsu_disco_dice": redondearSeguro(metricasOtsu["disco"]["dice"], 4),
        "otsu_disco_assd_px": redondearSeguro(metricasOtsu["disco"]["assd_px"], 2),
        "otsu_disco_hd95_px": redondearSeguro(metricasOtsu["disco"]["hd95_px"], 2),
        "otsu_disco_hd_px": redondearSeguro(metricasOtsu["disco"]["hd_px"], 2),
        "otsu_disco_bf_score": redondearSeguro(metricasOtsu["disco"]["bf_score"], 4),
        "otsu_copa_dice": redondearSeguro(metricasOtsu["copa"]["dice"], 4),
        "otsu_copa_assd_px": redondearSeguro(metricasOtsu["copa"]["assd_px"], 2),
        "otsu_copa_hd95_px": redondearSeguro(metricasOtsu["copa"]["hd95_px"], 2),
        "otsu_copa_hd_px": redondearSeguro(metricasOtsu["copa"]["hd_px"], 2),
        "otsu_copa_bf_score": redondearSeguro(metricasOtsu["copa"]["bf_score"], 4),
        "otsu_cdr_pred": redondearSeguro(metricasOtsu["cdr"]["cdr_pred"], 4),
        "otsu_cdr_abs_error": redondearSeguro(metricasOtsu["cdr"]["error_abs_cdr"], 4),
        "hough_disco_dice": redondearSeguro(metricasHough["disco"]["dice"], 4),
        "hough_disco_assd_px": redondearSeguro(metricasHough["disco"]["assd_px"], 2),
        "hough_disco_hd95_px": redondearSeguro(metricasHough["disco"]["hd95_px"], 2),
        "hough_disco_hd_px": redondearSeguro(metricasHough["disco"]["hd_px"], 2),
        "hough_disco_bf_score": redondearSeguro(metricasHough["disco"]["bf_score"], 4),
        "hough_copa_dice": redondearSeguro(metricasHough["copa"]["dice"], 4),
        "hough_copa_assd_px": redondearSeguro(metricasHough["copa"]["assd_px"], 2),
        "hough_copa_hd95_px": redondearSeguro(metricasHough["copa"]["hd95_px"], 2),
        "hough_copa_hd_px": redondearSeguro(metricasHough["copa"]["hd_px"], 2),
        "hough_copa_bf_score": redondearSeguro(metricasHough["copa"]["bf_score"], 4),
        "hough_cdr_pred": redondearSeguro(metricasHough["cdr"]["cdr_pred"], 4),
        "hough_cdr_gt": redondearSeguro(metricasHough["cdr"]["cdr_gt"], 4),
        "hough_cdr_abs_error": redondearSeguro(metricasHough["cdr"]["error_abs_cdr"], 4),
        "umbral_cdr_glaucoma": UMBRAL_CDR_GLAUCOMA,
        "diagnostico_pred": clasificarGlaucomaCdr(metricasHough["cdr"]["cdr_pred"], UMBRAL_CDR_GLAUCOMA)[1],
    }, carpetaBase=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
