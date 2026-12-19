import cv2
import numpy as np
import matplotlib.pyplot as plt

from auxiliares import (
    TAM_APERTURA,
    TAM_CIERRE,
    TOLERANCIA_FRONTERA_PX,
    bordesGuiaMitadLimpia,
    calcularUmbralOtsu,
    cargarImagenYgt,
    componentePrincipal,
    dibujarElipse,
    extraerBordesBinarios,
    guardarEjecucion,
    houghElipse,
    limpiarBordes,
    localizarYrecortarRoi,
)
from metricas import evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFigurasV1, imprimirDiagnostico, imprimirElipse, imprimirMetricas


# Variante 1: disco por Otsu + copa por Otsu sobre (G+B)/2 preprocesado + Convex Hull + Hough
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0007.jpg"
ESPEJO_HORIZONTAL = False
ETIQUETA_METODO = "v1_otsu_convex_hull_hough"
UMBRAL_CDR_GLAUCOMA = 0.4701   # Umbral de Youden calibrado en dev

TAM_CIERRE_VASOS = 60          # Cierre en grises que rellena las venas antes del Otsu de la copa
SIGMA_CENTRO_COPA = 0.25       # Anchura de la ponderacion por cercania al centro del disco (en radios)


def segmentarDisco(roiR, roiFov, centroRoi):
    """Disco: Otsu en R corregido -> apertura -> limpiar bordes -> cierre -> componente principal."""
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_APERTURA, TAM_APERTURA))
    kernelCierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_CIERRE, TAM_CIERRE))

    umbral = calcularUmbralOtsu(roiR, roiFov)
    mascaraOtsu = ((roiR > umbral) & roiFov).astype(np.uint8)
    aperturaSinLimpiar = cv2.morphologyEx(mascaraOtsu, cv2.MORPH_OPEN, kernelApertura)
    # Se limpian los bordes antes del cierre para que el cierre no pegue esas manchas al disco
    apertura = limpiarBordes(aperturaSinLimpiar, centroRoi)
    cierreSinFiltrar = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, kernelCierre)
    disco = componentePrincipal(cierreSinFiltrar)

    return {
        "umbral": umbral,
        "mascara_otsu": mascaraOtsu,
        "apertura_sin_limpiar": aperturaSinLimpiar,
        "apertura": apertura,
        "cierre_sin_filtrar": cierreSinFiltrar,
        "disco": disco,
    }


def quitarRampaEnMascara(canalGris, mascaraDisco):
    """Ajusta un plano de brillo a(x-xc) + b(y-yc) + c dentro del disco y resta su inclinacion."""
    dentro = mascaraDisco > 0
    filas, cols = np.nonzero(dentro)
    planoEnDisco = np.full(canalGris.shape, np.nan, dtype=np.float32)
    if cols.size < 10:
        return canalGris * mascaraDisco, planoEnDisco, (0.0, 0.0, 0.0)

    # Minimos cuadrados con los pixeles del disco
    xc, yc = float(cols.mean()), float(filas.mean())
    matriz = np.column_stack([cols - xc, filas - yc, np.ones_like(cols, dtype=np.float32)])
    coef, _, _, _ = np.linalg.lstsq(matriz, canalGris[dentro].astype(np.float32), rcond=None)
    pendienteX, pendienteY, nivelBase = float(coef[0]), float(coef[1]), float(coef[2])

    mallaY, mallaX = np.mgrid[0:canalGris.shape[0], 0:canalGris.shape[1]]
    planoInclinado = pendienteX * (mallaX - xc) + pendienteY * (mallaY - yc)
    planoEnDisco[dentro] = (planoInclinado + nivelBase)[dentro]

    # Restamos solo la pendiente y reescalamos el interior del disco a 0..255
    corregida = canalGris.astype(np.float32) - planoInclinado
    minVal = float(corregida[dentro].min())
    maxVal = float(corregida[dentro].max())
    if maxVal - minVal < 1e-3:
        return canalGris * mascaraDisco, planoEnDisco, (pendienteX, pendienteY, nivelBase)

    salida = np.zeros_like(canalGris, dtype=np.uint8)
    salida[dentro] = np.clip(np.round((corregida[dentro] - minVal) / (maxVal - minVal) * 255.0), 0, 255).astype(np.uint8)
    return salida, planoEnDisco, (pendienteX, pendienteY, nivelBase)


def envolventeConvexaMascara(mascaraBin, mascaraLimite):
    """Rellena la envolvente convexa de la mascara (las muescas de los vasos) sin salirse de mascaraLimite."""
    filas, cols = np.nonzero(mascaraBin)
    if cols.size < 3:
        return mascaraBin.copy()

    poligono = cv2.convexHull(np.column_stack([cols, filas]).astype(np.int32))
    envolvente = np.zeros_like(mascaraBin, dtype=np.uint8)
    cv2.fillConvexPoly(envolvente, poligono, 1)
    return (envolvente & (mascaraLimite > 0).astype(np.uint8)).astype(np.uint8)


def segmentarCopa(roiRgb, mascaraDisco, centroRoi):
    """Copa: (G+B)/2 -> cierre en grises (sin venas) -> sin rampa -> Otsu dentro del disco -> apertura -> limpiar bordes -> Convex Hull."""
    _, roiG, roiB = cv2.split(roiRgb)

    # Preprocesado del canal dentro del disco
    canalBase = np.round((roiG.astype(np.float32) + roiB.astype(np.float32)) * 0.5).astype(np.uint8)
    kernelVasos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_CIERRE_VASOS, TAM_CIERRE_VASOS))
    sinVasos = cv2.morphologyEx(canalBase, cv2.MORPH_CLOSE, kernelVasos)
    preparada, planoEnDisco, coefsRampa = quitarRampaEnMascara(sinVasos, mascaraDisco)

    # Otsu restringido al disco: solo compiten rim y copa
    dentroDisco = mascaraDisco == 1
    umbral = calcularUmbralOtsu(preparada, dentroDisco)
    mascaraOtsu = ((preparada > umbral) & dentroDisco).astype(np.uint8)
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_APERTURA, TAM_APERTURA))
    apertura = limpiarBordes(cv2.morphologyEx(mascaraOtsu, cv2.MORPH_OPEN, kernelApertura), centroRoi)

    # Sin componente principal: la envolvente vuelve a unir los trozos de copa partidos por una vena
    copa = envolventeConvexaMascara(apertura, mascaraLimite=mascaraDisco)

    return {
        "canal_base_disco": canalBase * mascaraDisco,
        "sin_vasos_disco": sinVasos * mascaraDisco,
        "plano_en_disco": planoEnDisco,
        "coefs_rampa": coefsRampa,
        "preparada": preparada,
        "umbral": umbral,
        "mascara_otsu": mascaraOtsu,
        "apertura": apertura,
        "copa": copa,
    }


def ajustarElipseDisco(mascaraDisco, usarMitadDerecha):
    """Ajusta la elipse del disco por Hough sobre la mitad limpia del contorno reflejada en espejo."""
    bordes = extraerBordesBinarios(mascaraDisco)
    bordesMitad, bordesGuia, xCorte = bordesGuiaMitadLimpia(bordes, mascaraDisco, usarMitadDerecha)
    elipse = houghElipse(bordesGuia)

    mascaraElipse = np.zeros_like(mascaraDisco, dtype=np.uint8)
    dibujarElipse(mascaraElipse, elipse, 1, grosor=-1)

    return {
        "bordes": bordes,
        "bordes_mitad": bordesMitad,
        "bordes_guia": bordesGuia,
        "x_corte": xCorte,
        "lado_guia": "derecha" if usarMitadDerecha else "izquierda",
        "elipse": elipse,
        "mascara": mascaraElipse,
    }


def ajustarElipseCopa(mascaraCopa, elipseDisco):
    """Ajusta la elipse de la copa por Hough sobre su contorno completo, favoreciendo centros cercanos al del disco."""
    bordes = extraerBordesBinarios(mascaraCopa)
    if elipseDisco is not None:
        centroDisco = (elipseDisco[0], elipseDisco[1])
        radioDisco = 0.5 * (elipseDisco[2] + elipseDisco[3])
        elipse = houghElipse(bordes, centroRef=centroDisco, radioRef=radioDisco, sigmaRel=SIGMA_CENTRO_COPA)
    else:
        elipse = houghElipse(bordes)

    mascaraElipse = np.zeros_like(mascaraCopa, dtype=np.uint8)
    dibujarElipse(mascaraElipse, elipse, 1, grosor=-1)
    return {"bordes": bordes, "elipse": elipse, "mascara": mascaraElipse}


def procesarImagen(rutaImagen, espejo=ESPEJO_HORIZONTAL, toleranciaPx=TOLERANCIA_FRONTERA_PX):
    """Ejecuta la Variante 1 completa sobre una imagen y la evalua frente al Ground Truth."""
    nombreImg, imgRgb, gtDisco, gtCopa = cargarImagenYgt(rutaImagen, espejo=espejo)

    # Paso 1: correccion de iluminacion, localizacion DoG y recorte de la ROI
    loc = localizarYrecortarRoi(imgRgb)
    # La mitad limpia del disco es la que mira hacia el centro de la imagen
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)

    # Paso 2: segmentacion del disco y, dentro de el, de la copa
    disco = segmentarDisco(loc["roi_r"], loc["roi_fov"], loc["centro_roi"])
    copa = segmentarCopa(loc["roi_rgb"], disco["disco"], loc["centro_roi"])

    # Paso 3: ajuste de elipses por Hough
    houghDisco = ajustarElipseDisco(disco["disco"], usarMitadDerecha)
    houghCopa = ajustarElipseCopa(copa["copa"], houghDisco["elipse"])

    # Paso 4: evaluacion de las mascaras de Otsu y de las elipses finales
    cajaRoi = loc["caja_roi"]
    return {
        "nombre": nombreImg, "img_rgb": imgRgb, "gt_disco": gtDisco, "gt_copa": gtCopa,
        "loc": loc, "disco": disco, "copa": copa, "hough_disco": houghDisco, "hough_copa": houghCopa,
        "metricas_loc": evaluarLocalizacion(loc["centro"], cajaRoi, gtDisco),
        "metricas_otsu": evaluarSegmentacion(disco["disco"], copa["copa"], gtDisco, gtCopa, cajaRoi, toleranciaPx),
        "metricas_final": evaluarSegmentacion(houghDisco["mascara"], houghCopa["mascara"], gtDisco, gtCopa, cajaRoi, toleranciaPx),
    }


def imprimirResumen(res):
    """Muestra por consola los datos principales de la ejecucion."""
    loc, metOtsu, metFinal = res["loc"], res["metricas_otsu"], res["metricas_final"]
    pendienteX, pendienteY, _ = res["copa"]["coefs_rampa"]
    metLoc = res["metricas_loc"]

    print(f"\n=== VARIANTE 1 - {res['nombre']} ===")
    print(f"Centro detectado: {loc['centro']} px | ROI (x1, y1, x2, y2) = {loc['caja_roi']}")
    print(f"Umbrales Otsu: disco = {res['disco']['umbral']:.0f} | copa = {res['copa']['umbral']:.0f}")
    print(f"Rampa en disco: dx = {pendienteX:+.3f}/px | dy = {pendienteY:+.3f}/px")
    imprimirElipse("Elipse disco", res["hough_disco"]["elipse"])
    imprimirElipse("Elipse copa", res["hough_copa"]["elipse"])
    print(f"Localizacion: error centroide = {metLoc['error_centroide_px']:.1f} px | "
          f"cobertura = {100 * metLoc['cobertura_disco_roi']:.1f} %")
    imprimirMetricas("Disco - Otsu", metOtsu["disco"])
    imprimirMetricas("Disco - Hough", metFinal["disco"])
    imprimirMetricas("Copa - Otsu + Convex Hull", metOtsu["copa"])
    imprimirMetricas("Copa - Hough", metFinal["copa"])
    for nombre, met in [("Otsu", metOtsu), ("Hough", metFinal)]:
        c = met["cdr"]
        print(f"CDR {nombre}: pred = {c['cdr_pred']:.3f} | GT = {c['cdr_gt']:.3f} | error = {c['error_cdr']:+.3f}")
    imprimirDiagnostico(res["nombre"], metFinal["cdr"]["cdr_pred"], UMBRAL_CDR_GLAUCOMA)


def main():
    res = procesarImagen(RUTA_IMAGEN)
    imprimirResumen(res)
    guardarEjecucion(crearFigurasV1(res, TAM_CIERRE_VASOS), f"{res['nombre']}_{ETIQUETA_METODO}")
    plt.show()


if __name__ == "__main__":
    main()
