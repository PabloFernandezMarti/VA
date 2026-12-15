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
    localizarDiscoDogFov,
    redondearSeguro,
)
from metricas import clasificarGlaucomaCdr, evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFigurasV2, imprimirSeccion, imprimirTabla


# Configuracion general de la Variante 2 (Copa por Perfiles Radiales RGB)
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0016.jpg"
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"
CARPETA_SALIDA = "ejecuciones"
ETIQUETA_METODO = "v2_copa_perfiles_radiales_rgb"
UMBRAL_CDR_GLAUCOMA = 0.5724

ESPEJO_HORIZONTAL = False
SIGMA_GAUSS = 50
SIGMA_FONDO = 150
UMBRAL_FOV = 10
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
PERCENTIL_TECHO_DISCO = 90    # Techo en percentil superior antes de Otsu para nivelar copas muy brillantes
TOLERANCIA_FRONTERA_PX = 5.0

# Parametros especificos de la deteccion de copa por perfiles radiales
NUM_RADIOS_COPA = 9
ANGULO_MAX_RADIOS = 80
TAM_CIERRE_1D_RADIO = 11
FRACCION_SALTO_RIM = 0.30


'''Corrige la iluminacion en el canal R, localiza el disco por DoG y recorta la ROI cuadrada.'''
def localizarYrecortarRoi(imgRgb, gtDisco, gtCopa, sigmaGauss=SIGMA_GAUSS, tamRoi=TAM_ROI, sigmaFondo=SIGMA_FONDO, umbralFov=UMBRAL_FOV):
    canalR, canalG, canalB = cv2.split(imgRgb)
    canalGb = (canalG.astype(np.float32) + canalB.astype(np.float32)) / 2.0
    canalGr = (canalG.astype(np.float32) + canalR.astype(np.float32)) / 2.0

    # Corregimos el fondo de iluminacion en el canal R completo
    rCorr, fondoR, mascaraFov = corregirIluminacionGaussFov(canalR, sigmaFondo=sigmaFondo, umbralFov=umbralFov)

    # Localizamos el disco con Diferencia de Gaussianas para evitar mesetas de luz
    (cx, cy), suavizado = localizarDiscoDogFov(canalGr, mascaraFov, sigmaDisco=sigmaGauss, sigmaFondo=sigmaFondo)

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
        "centro_roi": (cx - x1, cy - y1)
    }


'''Segmenta el disco en el canal R corregido y ajusta su elipse con Hough en la mitad limpia.'''
def segmentarYajustarDisco(roiR, tamApertura=TAM_APERTURA, tamCierre=TAM_CIERRE, centroRoi=None, roiFov=None, usarMitadDerecha=True, percentilTechoDisco=PERCENTIL_TECHO_DISCO):
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamApertura, tamApertura))
    kernelCierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamCierre, tamCierre))
    mascaraValidaR = roiFov if roiFov is not None else (roiR > UMBRAL_FOV)

    # Umbralizacion Otsu (con techo superior P90) y limpieza morfologica en cascada
    umbralR = calcularUmbralOtsu(roiR, mascaraValidaR, percentilTecho=percentilTechoDisco)
    mascaraR = ((roiR > umbralR) & mascaraValidaR).astype(np.uint8)
    aperturaRSinLimpiar = cv2.morphologyEx(mascaraR, cv2.MORPH_OPEN, kernelApertura)
    aperturaR = limpiarBordes(aperturaRSinLimpiar, centroRoi=centroRoi)
    cierreRSinFiltrar = cv2.morphologyEx(aperturaR, cv2.MORPH_CLOSE, kernelCierre)
    cierreR = componentePrincipal(cierreRSinFiltrar)

    # Extraemos el contorno, reflejamos la mitad limpia y ajustamos la elipse por Hough
    bordesR = extraerBordesBinarios(cierreR)
    bordesRMitad, bordesRGuia, xCorteR = bordesGuiaMitadLimpia(bordesR, cierreR, usarMitadDerecha)
    elipseDisco = houghElipse(bordesRGuia)

    mascaraElipR = np.zeros_like(cierreR, dtype=np.uint8)
    dibujarElipse(mascaraElipR, elipseDisco, 1, grosor=-1)

    otsuDisco = {
        "umbral_r": umbralR,
        "mascara_r": mascaraR,
        "apertura_r_sin_limpiar": aperturaRSinLimpiar,
        "apertura_r": aperturaR,
        "cierre_r_sin_filtrar": cierreRSinFiltrar,
        "cierre_r": cierreR,
    }
    houghDisco = {
        "bordes_r": bordesR,
        "bordes_r_mitad": bordesRMitad,
        "bordes_r_guia": bordesRGuia,
        "x_corte_r": xCorteR,
        "lado_guia": "derecha" if usarMitadDerecha else "izquierda",
        "elipse_disco": elipseDisco,
        "mascara_elip_r": mascaraElipR,
    }
    return otsuDisco, houghDisco


'''Detecta la copa centrandola en el disco y leyendo perfiles RGB desde el rim hacia el centro.'''
def detectarCopaV2(roiRgb, houghDisco, usarMitadDerecha=True, numRadios=NUM_RADIOS_COPA, anguloMax=ANGULO_MAX_RADIOS, tamCierre1d=TAM_CIERRE_1D_RADIO, fraccionSalto=FRACCION_SALTO_RIM):
    return detectarCopaPerfilesRadiales(
        roiRgb, houghDisco["mascara_elip_r"], houghDisco["elipse_disco"],
        usarMitadDerecha=usarMitadDerecha, numRadios=numRadios, anguloMax=anguloMax,
        tamCierre1d=tamCierre1d, fraccionSalto=fraccionSalto
    )


'''Imprime por consola el resumen de operaciones, radios, metricas y diagnostico de V2.'''
def imprimirResumenV2(nombreImg, loc, otsuDisco, houghDisco, copaRadial, metricasLoc, metricasOtsuDisco, metricasFinal):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]

    imprimirSeccion(f"1. OPERACIONES APLICADAS (VARIANTE 2 - PERFILES RGB) - Imagen: {nombreImg}")
    print(f"  * Preprocesado global : Espejo horizontal = {ESPEJO_HORIZONTAL} | Correccion fondo R = Gauss FOV (sigma={SIGMA_FONDO}, umbral FOV={UMBRAL_FOV})")
    print(f"  * Localizacion y ROI  : Maximo DoG en (G+R)/2 (sigma={SIGMA_GAUSS}-{SIGMA_FONDO}) | Recorte ROI = {TAM_ROI}x{TAM_ROI} px")
    print(f"  * Segmentacion Disco  : Otsu R corr. (techo P{PERCENTIL_TECHO_DISCO}) -> Apertura ({TAM_APERTURA}px) -> limpiarBordes -> Cierre ({TAM_CIERRE}px) -> comp. principal -> Hough mitad {houghDisco['lado_guia']}")
    print(
        f"  * Deteccion Copa (V2) : Centro = centro de elipseDisco | {NUM_RADIOS_COPA} radios en mitad {copaRadial['lado_radios']} "
        f"(+-{ANGULO_MAX_RADIOS} grados) | Cierre 1D venas = {TAM_CIERRE_1D_RADIO} | Salto desde rim = {FRACCION_SALTO_RIM:.2f}"
    )

    imprimirSeccion("2. DATOS EXTRAIDOS")
    print(f"  * Centroide detectado : ({cx}, {cy}) px | Recorte ROI: x=[{x1}, {x2}], y=[{y1}, {y2}]")
    print(f"  * Umbral Otsu Disco   : {otsuDisco['umbral_r']:.0f}")
    print(
        f"  * Ratio copa / disco  : mediana = {copaRadial['ratio_mediana']:.3f} | "
        f"media = {copaRadial['ratio_media']:.3f} ({len(copaRadial['perfiles'])} radios validos)"
    )

    print("\n  Elipses resultantes (coordenadas dentro de la ROI):")
    filasElipses = []
    for nombre, elipse in [("Disco (Hough)", houghDisco["elipse_disco"]), ("Copa (Radial RGB)", copaRadial["elipse_copa"])]:
        if elipse is not None:
            filasElipses.append([
                nombre,
                f"({elipse[0]:.1f}, {elipse[1]:.1f})",
                f"{elipse[2]:.1f} px",
                f"{elipse[3]:.1f} px",
                f"{elipse[4]:.1f} grados",
            ])
        else:
            filasElipses.append([nombre, "No detectada", "-", "-", "-"])
    imprimirTabla(
        ["Estructura", "Centro (x, y)", "Semieje a", "Semieje b", "Angulo"],
        filasElipses,
        alineaciones=["<", ">", ">", ">", ">"],
    )

    if copaRadial["perfiles"]:
        print("\n  Detalle por radio muestreado en la mitad limpia:")
        filasRadios = []
        for perfil in copaRadial["perfiles"]:
            filasRadios.append([
                f"{perfil['angulo_deg']:+.0f} grados",
                f"{perfil['radio_disco']:.1f} px",
                f"{perfil['nivel_rim']:.1f}",
                f"{perfil['nivel_copa']:.1f}",
                f"{perfil['umbral']:.1f}",
                f"{perfil['radio_rel']:.3f}",
            ])
        imprimirTabla(
            ["Angulo", "Radio Disco", "Nivel Rim (GB)", "Pico Copa (GB)", "Umbral", "r_copa / R_disco"],
            filasRadios,
            alineaciones=[">", ">", ">", ">", ">", ">"],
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
    filasSeg = [
        [
            "Disco - Otsu (cierre)",
            f"{metricasOtsuDisco['disco']['dice']:.3f}",
            f"{metricasOtsuDisco['disco']['iou']:.3f}",
            f"{metricasOtsuDisco['disco']['precision']:.3f}",
            f"{metricasOtsuDisco['disco']['sensibilidad']:.3f}",
            f"{metricasOtsuDisco['disco']['assd_px']:.1f} px",
            f"{metricasOtsuDisco['disco']['hd95_px']:.1f} px",
            f"{metricasOtsuDisco['disco']['hd_px']:.1f} px",
            f"{metricasOtsuDisco['disco']['bf_score']:.3f}",
        ],
        [
            "Disco - Hough Elipses",
            f"{metricasFinal['disco']['dice']:.3f}",
            f"{metricasFinal['disco']['iou']:.3f}",
            f"{metricasFinal['disco']['precision']:.3f}",
            f"{metricasFinal['disco']['sensibilidad']:.3f}",
            f"{metricasFinal['disco']['assd_px']:.1f} px",
            f"{metricasFinal['disco']['hd95_px']:.1f} px",
            f"{metricasFinal['disco']['hd_px']:.1f} px",
            f"{metricasFinal['disco']['bf_score']:.3f}",
        ],
        None,
        [
            "Copa - Perfiles RGB (V2)",
            f"{metricasFinal['copa']['dice']:.3f}",
            f"{metricasFinal['copa']['iou']:.3f}",
            f"{metricasFinal['copa']['precision']:.3f}",
            f"{metricasFinal['copa']['sensibilidad']:.3f}",
            f"{metricasFinal['copa']['assd_px']:.1f} px",
            f"{metricasFinal['copa']['hd95_px']:.1f} px",
            f"{metricasFinal['copa']['hd_px']:.1f} px",
            f"{metricasFinal['copa']['bf_score']:.3f}",
        ],
    ]
    imprimirTabla(
        ["Estructura / Metodo", "Dice", "IoU", "Prec", "Sens", "ASSD", "HD95", "HD", f"BF@{tol:.0f}px"],
        filasSeg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">", ">", ">"],
    )

    imprimirSeccion("4. METRICAS DE RATIO COPA-DISCO (CDR VERTICAL)")
    cdrInfo = metricasFinal["cdr"]
    imprimirTabla(
        ["Metodo", "Altura Disco", "Altura Copa", "CDR Pred.", "CDR GT", "Error", "|Error|"],
        [[
            "Disco Hough + Copa RGB",
            f"{cdrInfo['altura_disco_pred']} px (GT: {cdrInfo['altura_disco_gt']})",
            f"{cdrInfo['altura_copa_pred']} px (GT: {cdrInfo['altura_copa_gt']})",
            f"{cdrInfo['cdr_pred']:.3f}",
            f"{cdrInfo['cdr_gt']:.3f}",
            f"{cdrInfo['error_cdr']:+.3f}",
            f"{cdrInfo['error_abs_cdr']:.3f}",
        ]],
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    cdrFinal = metricasFinal["cdr"]["cdr_pred"]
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


'''Ejecuta el flujo completo de la Variante 2 sobre RUTA_IMAGEN y guarda las figuras.'''
def main():
    nombreImg, imgRgb, gtDisco, gtCopa = cargarImagenYgt(RUTA_IMAGEN, carpetaMascaras=CARPETA_MASCARAS, espejo=ESPEJO_HORIZONTAL)

    # Paso 1: correccion de iluminacion, localizacion DoG y recorte de ROI
    loc = localizarYrecortarRoi(imgRgb, gtDisco, gtCopa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    # Paso 2: segmentacion y ajuste Hough del disco
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)
    otsuDisco, houghDisco = segmentarYajustarDisco(
        loc["roi_r"], TAM_APERTURA, TAM_CIERRE,
        centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
        usarMitadDerecha=usarMitadDerecha,
        percentilTechoDisco=PERCENTIL_TECHO_DISCO,
    )

    # Paso 3: deteccion de la copa por perfiles radiales RGB en la mitad limpia
    copaRadial = detectarCopaV2(
        loc["roi_rgb"], houghDisco, usarMitadDerecha=usarMitadDerecha,
        numRadios=NUM_RADIOS_COPA, anguloMax=ANGULO_MAX_RADIOS,
        tamCierre1d=TAM_CIERRE_1D_RADIO, fraccionSalto=FRACCION_SALTO_RIM
    )

    # Paso 4: evaluacion cuantitativa
    metricasLoc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gtDisco)
    metricasOtsuDisco = evaluarSegmentacion(otsuDisco["cierre_r"], copaRadial["mascara_copa"], gtDisco, gtCopa, cajaRoi=loc["caja_roi"], toleranciaPx=TOLERANCIA_FRONTERA_PX)
    metricasFinal = evaluarSegmentacion(houghDisco["mascara_elip_r"], copaRadial["mascara_copa"], gtDisco, gtCopa, cajaRoi=loc["caja_roi"], toleranciaPx=TOLERANCIA_FRONTERA_PX)

    imprimirResumenV2(nombreImg, loc, otsuDisco, houghDisco, copaRadial, metricasLoc, metricasOtsuDisco, metricasFinal)

    configVis = {
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "tam_roi": TAM_ROI,
        "tam_apertura": TAM_APERTURA,
        "tam_cierre": TAM_CIERRE,
        "tam_cierre_1d": TAM_CIERRE_1D_RADIO,
    }
    figuras = crearFigurasV2(imgRgb, loc, otsuDisco, houghDisco, copaRadial, metricasOtsuDisco=metricasOtsuDisco, metricasFinal=metricasFinal, config=configVis)

    guardarEjecucion(figuras, parametros={
        "imagen": nombreImg,
        "metodo_tag": ETIQUETA_METODO,
        "metodo": "Gauss FOV (R) + Otsu/Hough Disco + Copa por Perfiles Radiales RGB en mitad limpia (V2)",
        "espejo_horizontal": ESPEJO_HORIZONTAL,
        "lado_radios": copaRadial["lado_radios"],
        "num_radios_copa": NUM_RADIOS_COPA,
        "angulo_max_radios": ANGULO_MAX_RADIOS,
        "tam_cierre_1d_radio": TAM_CIERRE_1D_RADIO,
        "fraccion_salto_rim": FRACCION_SALTO_RIM,
        "ratio_copa_mediana": redondearSeguro(copaRadial["ratio_mediana"], 4),
        "ratio_copa_media": redondearSeguro(copaRadial["ratio_media"], 4),
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "percentil_techo_disco": PERCENTIL_TECHO_DISCO,
        "umbral_otsu_r": otsuDisco["umbral_r"],
        "centroide": loc["centro"],
        "error_centroide_px": redondearSeguro(metricasLoc["error_centroide_px"], 2),
        "cobertura_disco_roi": redondearSeguro(metricasLoc["cobertura_disco_roi"], 4),
        "elipse_disco": tuple(round(float(v), 1) for v in houghDisco["elipse_disco"]) if houghDisco["elipse_disco"] else None,
        "elipse_copa": tuple(round(float(v), 1) for v in copaRadial["elipse_copa"]) if copaRadial["elipse_copa"] else None,
        "disco_dice": redondearSeguro(metricasFinal["disco"]["dice"], 4),
        "disco_assd_px": redondearSeguro(metricasFinal["disco"]["assd_px"], 2),
        "disco_hd95_px": redondearSeguro(metricasFinal["disco"]["hd95_px"], 2),
        "copa_dice": redondearSeguro(metricasFinal["copa"]["dice"], 4),
        "copa_assd_px": redondearSeguro(metricasFinal["copa"]["assd_px"], 2),
        "copa_hd95_px": redondearSeguro(metricasFinal["copa"]["hd95_px"], 2),
        "copa_bf_score": redondearSeguro(metricasFinal["copa"]["bf_score"], 4),
        "cdr_pred": redondearSeguro(metricasFinal["cdr"]["cdr_pred"], 4),
        "cdr_gt": redondearSeguro(metricasFinal["cdr"]["cdr_gt"], 4),
        "cdr_abs_error": redondearSeguro(metricasFinal["cdr"]["error_abs_cdr"], 4),
        "umbral_cdr_glaucoma": UMBRAL_CDR_GLAUCOMA,
        "diagnostico_pred": clasificarGlaucomaCdr(metricasFinal["cdr"]["cdr_pred"], UMBRAL_CDR_GLAUCOMA)[1],
    }, carpetaBase=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
