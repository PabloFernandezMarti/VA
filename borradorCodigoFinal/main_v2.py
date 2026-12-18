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
from visualizacion import crearFigurasV2, imprimirDiagnostico, imprimirElipse, imprimirMetricas


# Variante 2: disco por Otsu con techo por percentil automatico + copa por perfiles radiales de color
RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/g0016.jpg"
ESPEJO_HORIZONTAL = False
ETIQUETA_METODO = "v2_copa_perfiles_radiales_rgb"
UMBRAL_CDR_GLAUCOMA = 0.5679                 # Umbral de Youden calibrado en dev

PERCENTILES_CANDIDATOS = range(80, 97)      # Techos que se prueban para el Otsu del disco (P80 a P96)
NUM_RADIOS_COPA = 9
ANGULO_MAX_RADIOS = 80                      # Radios entre -80 y +80 grados para evitar las arcadas vasculares
NUM_MUESTRAS_RADIO = 80
TAM_CIERRE_1D_RADIO = 11                    # Cierre 1D que rellena las venas que cruzan cada radio
FRACCION_SALTO_RIM = 0.30                   # Fraccion del salto rim -> copa a partir de la cual empieza la copa
ZONA_RIM = (0.78, 0.92)                     # Tramo del radio (fraccion del disco) donde se mide el nivel estable del rim
ZONA_COPA = (0.0, 0.40)                     # Tramo del radio donde se mide el brillo maximo de la copa


def segmentarYajustarDisco(roiR, roiFov, centroRoi, percentilTecho, usarMitadDerecha):
    """Disco: Otsu con techo por percentil -> apertura -> limpiar bordes -> cierre -> componente principal -> Hough en la mitad limpia."""
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_APERTURA, TAM_APERTURA))
    kernelCierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_CIERRE, TAM_CIERRE))

    # Otsu recortando los brillos por encima del percentil y limpieza morfologica en cascada
    umbral = calcularUmbralOtsu(roiR, roiFov, percentilTecho)
    mascaraOtsu = ((roiR > umbral) & roiFov).astype(np.uint8)
    aperturaSinLimpiar = cv2.morphologyEx(mascaraOtsu, cv2.MORPH_OPEN, kernelApertura)
    apertura = limpiarBordes(aperturaSinLimpiar, centroRoi)
    cierreSinFiltrar = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, kernelCierre)
    mascaraDisco = componentePrincipal(cierreSinFiltrar)

    # Contorno, mitad limpia reflejada en espejo y elipse por Hough
    bordes = extraerBordesBinarios(mascaraDisco)
    bordesMitad, bordesGuia, xCorte = bordesGuiaMitadLimpia(bordes, mascaraDisco, usarMitadDerecha)
    elipse = houghElipse(bordesGuia)
    mascaraElipse = np.zeros_like(mascaraDisco, dtype=np.uint8)
    dibujarElipse(mascaraElipse, elipse, 1, grosor=-1)

    disco = {
        "umbral": umbral,
        "percentil": percentilTecho,
        "mascara_otsu": mascaraOtsu,
        "apertura_sin_limpiar": aperturaSinLimpiar,
        "apertura": apertura,
        "cierre_sin_filtrar": cierreSinFiltrar,
        "disco": mascaraDisco,
    }
    houghDisco = {
        "bordes": bordes,
        "bordes_mitad": bordesMitad,
        "bordes_guia": bordesGuia,
        "x_corte": xCorte,
        "lado_guia": "derecha" if usarMitadDerecha else "izquierda",
        "elipse": elipse,
        "mascara": mascaraElipse,
    }
    return disco, houghDisco


def segmentarDiscoPercentilAuto(loc, usarMitadDerecha):
    """Prueba cada percentil techo y se queda con el disco cuya mascara de Otsu mejor encaja (IoU) con su elipse de Hough."""
    mejorEncaje = -1.0
    for percentil in PERCENTILES_CANDIDATOS:
        disco, houghDisco = segmentarYajustarDisco(loc["roi_r"], loc["roi_fov"], loc["centro_roi"], percentil, usarMitadDerecha)

        mascara = disco["disco"] > 0
        elipse = houghDisco["mascara"] > 0
        encaje = (mascara & elipse).sum() / max((mascara | elipse).sum(), 1)
        if encaje > mejorEncaje:
            mejorEncaje, mejorDisco, mejorHough = encaje, disco, houghDisco
    return mejorDisco, mejorHough


def cierre1D(perfil):
    """Cierre morfologico 1D de un perfil radial: rellena las caidas estrechas que producen las venas."""
    columna = perfil.reshape(-1, 1).astype(np.float32)
    kernel = np.ones((TAM_CIERRE_1D_RADIO, 1), np.uint8)
    return cv2.morphologyEx(columna, cv2.MORPH_CLOSE, kernel).ravel()


def muestrearPerfilesRadiales(roiRgb, mascaraDisco, elipseDisco, usarMitadDerecha):
    """Muestrea el color RGB a lo largo de radios desde el centro del disco hasta su borde en la mitad limpia."""
    xc, yc, semiejeA, semiejeB, _, _ = elipseDisco
    alto, ancho = roiRgb.shape[:2]

    if usarMitadDerecha:
        angulosGrados = np.linspace(-ANGULO_MAX_RADIOS, ANGULO_MAX_RADIOS, NUM_RADIOS_COPA)
    else:
        angulosGrados = np.linspace(180 - ANGULO_MAX_RADIOS, 180 + ANGULO_MAX_RADIOS, NUM_RADIOS_COPA)

    rNorm = np.linspace(0.0, 1.0, NUM_MUESTRAS_RADIO, dtype=np.float32)
    pasos = np.arange(0, int(max(semiejeA, semiejeB) * 1.4) + 2)

    perfiles = []
    for angDeg in angulosGrados:
        rad = np.deg2rad(angDeg)
        dx, dy = float(np.cos(rad)), float(np.sin(rad))

        # Hasta donde llega el disco en esta direccion
        px = np.clip(np.round(xc + pasos * dx).astype(int), 0, ancho - 1)
        py = np.clip(np.round(yc + pasos * dy).astype(int), 0, alto - 1)
        dentroDisco = np.where(mascaraDisco[py, px] > 0)[0]
        if dentroDisco.size < 20:
            continue

        radioDisco = float(dentroDisco.max())
        pxMuestra = np.clip(np.round(xc + (rNorm * radioDisco) * dx).astype(int), 0, ancho - 1)
        pyMuestra = np.clip(np.round(yc + (rNorm * radioDisco) * dy).astype(int), 0, alto - 1)
        perfiles.append({
            "angulo_deg": float(angDeg),
            "dx": dx,
            "dy": dy,
            "radio_disco": radioDisco,
            "r_norm": rNorm,
            "R": roiRgb[pyMuestra, pxMuestra, 0].astype(np.float32),
            "G": roiRgb[pyMuestra, pxMuestra, 1].astype(np.float32),
            "B": roiRgb[pyMuestra, pxMuestra, 2].astype(np.float32),
            "x_fin": float(xc + radioDisco * dx),
            "y_fin": float(yc + radioDisco * dy),
        })
    return perfiles


def detectarRadioCopaEnPerfil(perfil):
    """Busca el borde de la copa en un perfil leyendo (G+B)/2 desde el rim hacia el centro."""
    rNorm = perfil["r_norm"]

    # Cierre 1D para tapar venas y suavizado replicando los extremos
    filtro = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    filtro /= filtro.sum()
    limpio = {canal: np.convolve(np.pad(cierre1D(perfil[canal]), 2, mode="edge"), filtro, mode="valid") for canal in "RGB"}

    # Solo (G+B)/2 decide el corte: cae mucho al pasar de la copa palida al rim anaranjado.
    # El canal R se conserva unicamente para dibujarlo en la figura de perfiles.
    gbLimpio = 0.5 * (limpio["G"] + limpio["B"])
    nivelRim = float(np.median(gbLimpio[(rNorm >= ZONA_RIM[0]) & (rNorm <= ZONA_RIM[1])]))
    nivelCopa = float(np.max(gbLimpio[(rNorm >= ZONA_COPA[0]) & (rNorm <= ZONA_COPA[1])]))

    if nivelCopa - nivelRim < 1e-4:
        # Perfil plano: sin salto claro entre rim y copa
        radioRel = 0.50
        umbral = nivelRim
    else:
        umbral = nivelRim + FRACCION_SALTO_RIM * (nivelCopa - nivelRim)
        radioRel = 0.35
        # Avanzamos desde fuera hacia el centro para no cortarnos antes por una vena interna
        for idx in np.where(rNorm <= 0.90)[0][::-1]:
            if gbLimpio[idx] >= umbral:
                radioRel = float(rNorm[idx])
                break

    return {
        "radio_rel": radioRel,
        "R_limpio": limpio["R"],
        "G_limpio": limpio["G"],
        "B_limpio": limpio["B"],
        "GB_limpio": gbLimpio,
        "nivel_rim": nivelRim,
        "nivel_copa": nivelCopa,
        "umbral": umbral,
    }


def detectarCopaPerfilesRadiales(roiRgb, houghDisco, usarMitadDerecha):
    """Copa como elipse concentrica a la del disco, escalada con la mediana de los cortes de los radios."""
    elipseDisco = houghDisco["elipse"]
    mascaraCopa = np.zeros_like(houghDisco["mascara"], dtype=np.uint8)
    if elipseDisco is None:
        return {"elipse_copa": None, "mascara_copa": mascaraCopa, "ratio_mediana": np.nan, "perfiles": []}

    xc, yc, semiejeA, semiejeB, anguloDisco, _ = elipseDisco
    perfiles = muestrearPerfilesRadiales(roiRgb, houghDisco["mascara"], elipseDisco, usarMitadDerecha)

    radiosRel = []
    for perfil in perfiles:
        perfil.update(detectarRadioCopaEnPerfil(perfil))
        distCopa = perfil["radio_rel"] * perfil["radio_disco"]
        perfil["x_copa"] = float(xc + distCopa * perfil["dx"])
        perfil["y_copa"] = float(yc + distCopa * perfil["dy"])
        radiosRel.append(perfil["radio_rel"])

    # La mediana evita que un radio afectado por una vena distorsione el resultado
    ratioMediana = float(np.median(radiosRel)) if radiosRel else 0.50
    elipseCopa = (xc, yc, semiejeA * ratioMediana, semiejeB * ratioMediana, anguloDisco, len(radiosRel))
    dibujarElipse(mascaraCopa, elipseCopa, 1, grosor=-1)

    return {"elipse_copa": elipseCopa, "mascara_copa": mascaraCopa, "ratio_mediana": ratioMediana, "perfiles": perfiles}


def procesarImagen(rutaImagen, espejo=ESPEJO_HORIZONTAL, toleranciaPx=TOLERANCIA_FRONTERA_PX):
    """Ejecuta la Variante 2 completa sobre una imagen y la evalua frente al Ground Truth."""
    nombreImg, imgRgb, gtDisco, gtCopa = cargarImagenYgt(rutaImagen, espejo=espejo)

    # Paso 1: correccion de iluminacion, localizacion DoG y recorte de la ROI
    loc = localizarYrecortarRoi(imgRgb)
    # La mitad limpia del disco es la que mira hacia el centro de la imagen
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)

    # Paso 2: disco con el percentil techo que mejor encaja con su elipse
    disco, houghDisco = segmentarDiscoPercentilAuto(loc, usarMitadDerecha)

    # Paso 3: copa por perfiles radiales en la mitad limpia
    copa = detectarCopaPerfilesRadiales(loc["roi_rgb"], houghDisco, usarMitadDerecha)

    # Paso 4: evaluacion (la columna "otsu" del CSV usa el disco de Otsu con la misma copa)
    cajaRoi = loc["caja_roi"]
    return {
        "nombre": nombreImg, "img_rgb": imgRgb, "gt_disco": gtDisco, "gt_copa": gtCopa,
        "loc": loc, "disco": disco, "hough_disco": houghDisco, "copa": copa,
        "metricas_loc": evaluarLocalizacion(loc["centro"], cajaRoi, gtDisco),
        "metricas_otsu": evaluarSegmentacion(disco["disco"], copa["mascara_copa"], gtDisco, gtCopa, cajaRoi, toleranciaPx),
        "metricas_final": evaluarSegmentacion(houghDisco["mascara"], copa["mascara_copa"], gtDisco, gtCopa, cajaRoi, toleranciaPx),
    }


def imprimirResumen(res):
    """Muestra por consola los datos principales de la ejecucion."""
    loc, copa, metFinal = res["loc"], res["copa"], res["metricas_final"]
    metLoc = res["metricas_loc"]

    print(f"\n=== VARIANTE 2 - {res['nombre']} ===")
    print(f"Centro detectado: {loc['centro']} px | ROI (x1, y1, x2, y2) = {loc['caja_roi']}")
    print(f"Disco: percentil techo elegido = P{res['disco']['percentil']} | umbral Otsu = {res['disco']['umbral']:.0f}")
    print(f"Copa: ratio copa/disco (mediana) = {copa['ratio_mediana']:.3f} con {len(copa['perfiles'])} radios validos")
    for perfil in copa["perfiles"]:
        print(f"  radio {perfil['angulo_deg']:+4.0f} grados: rim = {perfil['nivel_rim']:.1f} | "
              f"copa = {perfil['nivel_copa']:.1f} | umbral = {perfil['umbral']:.1f} | r_copa/R_disco = {perfil['radio_rel']:.3f}")
    imprimirElipse("Elipse disco", res["hough_disco"]["elipse"])
    imprimirElipse("Elipse copa", copa["elipse_copa"])
    print(f"Localizacion: error centroide = {metLoc['error_centroide_px']:.1f} px | "
          f"cobertura = {100 * metLoc['cobertura_disco_roi']:.1f} %")
    imprimirMetricas("Disco - Otsu", res["metricas_otsu"]["disco"])
    imprimirMetricas("Disco - Hough", metFinal["disco"])
    imprimirMetricas("Copa - Perfiles radiales", metFinal["copa"])
    c = metFinal["cdr"]
    print(f"CDR: pred = {c['cdr_pred']:.3f} | GT = {c['cdr_gt']:.3f} | error = {c['error_cdr']:+.3f}")
    imprimirDiagnostico(res["nombre"], c["cdr_pred"], UMBRAL_CDR_GLAUCOMA)


def main():
    res = procesarImagen(RUTA_IMAGEN)
    imprimirResumen(res)
    guardarEjecucion(crearFigurasV2(res, TAM_CIERRE_1D_RADIO, ZONA_RIM), f"{res['nombre']}_{ETIQUETA_METODO}")
    plt.show()


if __name__ == "__main__":
    main()
