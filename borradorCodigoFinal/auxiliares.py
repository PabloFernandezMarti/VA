import json
import os

import cv2
import numpy as np


# Parametros comunes a las dos variantes
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"
CARPETA_SALIDA = "ejecuciones"
SIGMA_DISCO = 50              # Suavizado a escala del disco en la DoG de localizacion
SIGMA_FONDO = 150             # Suavizado del fondo de iluminacion (DoG y correccion del canal R)
UMBRAL_FOV = 10               # Por debajo de este valor en R se considera borde negro exterior al ojo
MARGEN_FOV = 60               # Margen junto al borde del ojo donde no se busca el disco
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0


def cargarImagenYgt(rutaImagen, espejo=False):
    """Carga la imagen en RGB y las mascaras de referencia del disco y la copa."""
    imgBgr = cv2.imread(rutaImagen)
    if imgBgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {rutaImagen}")
    # OpenCV lee en BGR, lo pasamos a RGB para trabajar y visualizar bien
    imgRgb = cv2.cvtColor(imgBgr, cv2.COLOR_BGR2RGB)

    nombreImg = os.path.splitext(os.path.basename(rutaImagen))[0]
    rutaGt = os.path.join(CARPETA_MASCARAS, f"{nombreImg}.png")
    gt = cv2.imread(rutaGt, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"No se pudo cargar la mascara Ground Truth: {rutaGt}")

    # En las mascaras: 0 es fondo, 1 es anillo (rim) y 2 es copa
    gtDisco = (gt >= 1).astype(np.uint8)
    gtCopa = (gt == 2).astype(np.uint8)

    # El espejo horizontal sirve para comprobar que el metodo funciona con el disco en el otro lado
    if espejo:
        imgRgb = cv2.flip(imgRgb, 1)
        gtDisco = cv2.flip(gtDisco, 1)
        gtCopa = cv2.flip(gtCopa, 1)

    return nombreImg, imgRgb, gtDisco, gtCopa


def cargarEtiquetasIndice():
    """Lee index.json y devuelve la etiqueta (0 sano, 1 glaucoma) de cada imagen."""
    if not os.path.exists(RUTA_INDEX):
        return {}
    with open(RUTA_INDEX, encoding="utf-8") as archivo:
        datos = json.load(archivo)
    # El indice tambien tiene campos generales (nombre, tamano...) que no son imagenes
    return {clave: valor for clave, valor in datos.items() if isinstance(valor, dict) and "label" in valor}


def guardarEjecucion(figuras, nombreCarpeta):
    """Guarda las figuras generadas dentro de ejecuciones/<nombreCarpeta>/."""
    carpeta = os.path.join(CARPETA_SALIDA, nombreCarpeta)
    os.makedirs(carpeta, exist_ok=True)
    for nombreArchivo, figura in figuras.items():
        figura.savefig(os.path.join(carpeta, nombreArchivo), dpi=150, bbox_inches="tight")
    print(f"Ejecucion guardada en: {carpeta}")


def corregirIluminacionGaussFov(canalR):
    """Estima el fondo de iluminacion del canal R con un Gauss normalizado al FOV y lo resta."""
    mascaraFov = canalR > UMBRAL_FOV
    fovFloat = mascaraFov.astype(np.float32)
    rFloat = canalR.astype(np.float32)

    # Dividimos entre el suavizado de la mascara para que el borde negro no oscurezca el fondo
    numerador = cv2.GaussianBlur(rFloat * fovFloat, (0, 0), sigmaX=SIGMA_FONDO)
    denominador = cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=SIGMA_FONDO)
    fondo = np.zeros_like(rFloat)
    validos = denominador > 1e-3
    fondo[validos] = numerador[validos] / denominador[validos]

    # Restamos el fondo y centramos en 128 para mantener el rango 0..255
    rCorregido = np.clip(rFloat - fondo + 128.0, 0.0, 255.0)
    rCorregido[~mascaraFov] = 0.0

    # El fondo solo se devuelve para mostrarlo en la figura 1
    fondoVis = np.clip(fondo, 0.0, 255.0)
    fondoVis[~mascaraFov] = 0.0
    return np.round(rCorregido).astype(np.uint8), np.round(fondoVis).astype(np.uint8), mascaraFov


def localizarDiscoDogFov(canalGr, mascaraFov):
    """Localiza el disco como el maximo de una Diferencia de Gaussianas (DoG) normalizada al FOV."""
    alto, ancho = canalGr.shape[:2]

    # Trabajamos a 1/4 de resolucion para que los suavizados con sigma grande sean rapidos
    escala = 4
    anchoReducido, altoReducido = ancho // escala, alto // escala
    grReducido = cv2.resize(canalGr.astype(np.float32), (anchoReducido, altoReducido), interpolation=cv2.INTER_AREA)
    fovReducido = cv2.resize(mascaraFov.astype(np.uint8), (anchoReducido, altoReducido), interpolation=cv2.INTER_NEAREST) > 0
    fovFloat = fovReducido.astype(np.float32)

    sigma1 = float(SIGMA_DISCO) / escala
    sigma2 = float(SIGMA_FONDO) / escala
    peso1 = np.maximum(cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=sigma1), 1e-6)
    peso2 = np.maximum(cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=sigma2), 1e-6)

    # Restamos el desenfoque ancho (mesetas de luz) al desenfoque del disco para quedarnos solo con el disco
    gaussDisco = cv2.GaussianBlur(grReducido * fovFloat, (0, 0), sigmaX=sigma1) / peso1
    gaussMeseta = cv2.GaussianBlur(grReducido * fovFloat, (0, 0), sigmaX=sigma2) / peso2
    mapaDog = gaussDisco - gaussMeseta

    # Encogemos el FOV para ignorar reflejos pegados al borde circular del ojo
    tamMargen = int(round(MARGEN_FOV / escala))
    kernelMargen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tamMargen + 1, 2 * tamMargen + 1))
    fovInterior = cv2.erode(fovReducido.astype(np.uint8), kernelMargen) > 0
    mascaraBusqueda = fovInterior if np.any(fovInterior) else fovReducido

    # Buscamos el pico maximo y devolvemos sus coordenadas a la resolucion original
    mapaBusqueda = np.where(mascaraBusqueda, mapaDog, -1e9).astype(np.float32)
    _, _, _, (cxRed, cyRed) = cv2.minMaxLoc(mapaBusqueda)
    cx = int(np.clip(round((cxRed + 0.5) * escala), 0, ancho - 1))
    cy = int(np.clip(round((cyRed + 0.5) * escala), 0, alto - 1))

    # Parte positiva del mapa DoG a tamano original, solo para la figura 1
    mapaVisRed = np.where(fovReducido, np.maximum(mapaDog, 0.0), 0.0).astype(np.float32)
    mapaVis = cv2.resize(mapaVisRed, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    mapaVis[~mascaraFov] = 0.0
    return (cx, cy), mapaVis


def localizarYrecortarRoi(imgRgb):
    """Corrige la iluminacion del canal R, localiza el disco por DoG y recorta una ROI cuadrada."""
    canalR, canalG, _ = cv2.split(imgRgb)
    canalGr = (canalG.astype(np.float32) + canalR.astype(np.float32)) / 2.0

    rCorr, fondoR, mascaraFov = corregirIluminacionGaussFov(canalR)
    (cx, cy), mapaDog = localizarDiscoDogFov(canalGr, mascaraFov)

    # Ajustamos el recorte para no salirnos de los limites de la imagen
    alto, ancho = imgRgb.shape[:2]
    mitad = TAM_ROI // 2
    x1 = max(0, min(cx - mitad, ancho - TAM_ROI))
    y1 = max(0, min(cy - mitad, alto - TAM_ROI))
    x2 = min(ancho, x1 + TAM_ROI)
    y2 = min(alto, y1 + TAM_ROI)

    return {
        "centro": (cx, cy),
        "caja_roi": (x1, y1, x2, y2),
        "centro_roi": (cx - x1, cy - y1),
        "roi_rgb": imgRgb[y1:y2, x1:x2],
        "roi_r": rCorr[y1:y2, x1:x2],
        "roi_fov": mascaraFov[y1:y2, x1:x2],
        # Solo para la figura 1
        "fondo_r": fondoR,
        "r_corr": rCorr,
        "mapa_dog": mapaDog,
    }


def calcularUmbralOtsu(imagen, mascaraValida, percentilTecho=None):
    """Umbral de Otsu usando solo los pixeles de la mascara; opcionalmente recorta los brillos por encima de un percentil."""
    pixeles = imagen[mascaraValida]
    if percentilTecho is not None and pixeles.size > 0:
        techo = np.percentile(pixeles, percentilTecho)
        pixeles = np.minimum(pixeles, techo).astype(imagen.dtype)
    datos = pixeles.reshape(-1, 1) if pixeles.size > 0 else imagen
    umbral, _ = cv2.threshold(datos, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


def limpiarBordes(mascaraBin, centroRoi):
    """Elimina las regiones que tocan los bordes de la ROI salvo la que contiene el centro."""
    numRegiones, etiquetas = cv2.connectedComponents(mascaraBin)
    if numRegiones <= 1:
        return mascaraBin

    # Region del centro (o la mas cercana si justo en el centro hay un hueco)
    rx, ry = int(centroRoi[0]), int(centroRoi[1])
    etiquetaProtegida = 0
    if 0 <= ry < etiquetas.shape[0] and 0 <= rx < etiquetas.shape[1]:
        etiquetaProtegida = int(etiquetas[ry, rx])
    if etiquetaProtegida == 0:
        filas, cols = np.nonzero(etiquetas)
        masCercano = int(np.argmin((cols - rx) ** 2 + (filas - ry) ** 2))
        etiquetaProtegida = int(etiquetas[filas[masCercano], cols[masCercano]])

    enBorde = np.unique(np.concatenate([etiquetas[0, :], etiquetas[-1, :], etiquetas[:, 0], etiquetas[:, -1]]))
    limpia = mascaraBin.copy()
    for etiqueta in enBorde:
        if etiqueta != 0 and etiqueta != etiquetaProtegida:
            limpia[etiquetas == etiqueta] = 0

    return limpia if np.any(limpia) else mascaraBin


def componentePrincipal(mascaraBin):
    """Conserva unicamente la region blanca de mayor area."""
    numRegiones, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(mascaraBin)
    if numRegiones <= 2:
        return mascaraBin
    # La etiqueta 0 es el fondo
    etiquetaMayor = 1 + int(np.argmax(estadisticas[1:, cv2.CC_STAT_AREA]))
    return (etiquetas == etiquetaMayor).astype(np.uint8)


def segmentarDisco(roiR, roiFov, centroRoi, percentilTecho=None):
    """Segmenta el disco: Otsu en R corregido -> apertura -> limpiar bordes -> cierre -> componente principal."""
    kernelApertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_APERTURA, TAM_APERTURA))
    kernelCierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAM_CIERRE, TAM_CIERRE))

    umbral = calcularUmbralOtsu(roiR, roiFov, percentilTecho)
    mascaraOtsu = ((roiR > umbral) & roiFov).astype(np.uint8)
    aperturaSinLimpiar = cv2.morphologyEx(mascaraOtsu, cv2.MORPH_OPEN, kernelApertura)
    # Se limpian los bordes antes del cierre para que el cierre no pegue esas manchas al disco
    apertura = limpiarBordes(aperturaSinLimpiar, centroRoi)
    cierreSinFiltrar = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, kernelCierre)
    disco = componentePrincipal(cierreSinFiltrar)

    return {
        "umbral": umbral,
        "percentil": percentilTecho,
        "mascara_otsu": mascaraOtsu,
        "apertura_sin_limpiar": aperturaSinLimpiar,
        "apertura": apertura,
        "cierre_sin_filtrar": cierreSinFiltrar,
        "disco": disco,
    }


def extraerBordesBinarios(mascaraBin):
    """Contorno de 1 pixel: la mascara menos su erosion."""
    return (mascaraBin - cv2.erode(mascaraBin, np.ones((3, 3), np.uint8))).astype(np.uint8)


def bordesGuiaMitadLimpia(bordesBin, mascaraBin, usarMitadDerecha):
    """Se queda con la mitad del contorno orientada al centro del ojo y la refleja en espejo."""
    _, colsMascara = np.nonzero(mascaraBin)
    if colsMascara.size == 0:
        return bordesBin.copy(), bordesBin.copy(), bordesBin.shape[1] // 2

    # Cortamos por el centroide horizontal de la mascara
    xCorte = int(round(colsMascara.mean()))
    bordesMitad = bordesBin.copy()
    if usarMitadDerecha:
        bordesMitad[:, :xCorte] = 0
    else:
        bordesMitad[:, xCorte + 1:] = 0

    # Reflejamos esa mitad respecto al eje vertical x = xCorte
    bordesGuia = bordesMitad.copy()
    filasMitad, colsMitad = np.nonzero(bordesMitad)
    colsReflejadas = 2 * xCorte - colsMitad
    dentro = (colsReflejadas >= 0) & (colsReflejadas < bordesBin.shape[1])
    bordesGuia[filasMitad[dentro], colsReflejadas[dentro]] = 1

    return bordesMitad, bordesGuia, xCorte


def houghElipse(bordesBin, centroRef=None, radioRef=None, sigmaRel=0.25, escala=0.15, ratioMin=0.6, pasoB=1.5):
    """Transformada de Hough para elipses (Xie y Ji): pares de puntos como extremos del eje mayor y votacion del semieje menor.

    Si se indica centroRef, los votos se ponderan con una gaussiana segun la distancia del centro candidato a ese punto.
    Devuelve (xc, yc, a, b, angulo_grados, votos) o None.
    """
    filas, cols = np.nonzero(bordesBin)
    if cols.size < 10:
        return None

    # Reducimos resolucion y limitamos a 120 puntos para que el calculo sea rapido
    puntos = np.unique(np.column_stack((np.round(cols * escala), np.round(filas * escala))), axis=0)
    if len(puntos) > 120:
        puntos = puntos[np.linspace(0, len(puntos) - 1, 120, dtype=int)]

    # Acotamos el tamano permitido del eje mayor segun el tamano del contorno
    tamMax = max(puntos[:, 0].max() - puntos[:, 0].min(), puntos[:, 1].max() - puntos[:, 1].min())
    ejeMin, ejeMax = max(6.0, tamMax * 0.55), tamMax * 1.15

    px, py = puntos[:, 0], puntos[:, 1]
    if centroRef is not None:
        cxRefEsc, cyRefEsc = centroRef[0] * escala, centroRef[1] * escala
        radioRefEsc = max(1.0, radioRef * escala)

    mejorPuntuacion = -1.0
    mejorElipse = None

    # Probamos pares de puntos como extremos candidatos del eje mayor
    for i in range(len(puntos) - 1):
        distancias = np.hypot(px[i + 1:] - px[i], py[i + 1:] - py[i])

        for desplaz in np.where((distancias >= ejeMin) & (distancias <= ejeMax))[0]:
            j = i + 1 + desplaz
            semiejeA = 0.5 * distancias[desplaz]
            x0, y0 = 0.5 * (px[i] + px[j]), 0.5 * (py[i] + py[j])
            angulo = np.arctan2(py[j] - py[i], px[j] - px[i])
            cosA, senA = np.cos(angulo), np.sin(angulo)

            # Llevamos todos los puntos al sistema de coordenadas rotado de la elipse candidata
            rx, ry = px - x0, py - y0
            coordU = rx * cosA + ry * senA
            coordV = -rx * senA + ry * cosA

            # Despejamos el semieje menor b que hace pasar la elipse por cada punto de borde
            u2EntreA2 = (coordU * coordU) / (semiejeA * semiejeA)
            validos = u2EntreA2 < 0.99
            if not np.any(validos):
                continue
            valoresB = np.sqrt((coordV[validos] ** 2) / (1.0 - u2EntreA2[validos]))
            bValidos = valoresB[(valoresB >= ratioMin * semiejeA) & (valoresB <= semiejeA * 1.05)]
            if bValidos.size == 0:
                continue

            # Votacion 1D para elegir el semieje menor b con mas apoyo
            votosPorB = np.bincount(np.floor(bValidos / pasoB).astype(np.int32))
            indiceMejor = int(np.argmax(votosPorB))
            votos = int(votosPorB[indiceMejor])

            if centroRef is not None:
                distRel = np.hypot(x0 - cxRefEsc, y0 - cyRefEsc) / radioRefEsc
                puntuacion = votos * float(np.exp(-0.5 * (distRel / sigmaRel) ** 2))
            else:
                puntuacion = float(votos)

            if puntuacion > mejorPuntuacion:
                mejorPuntuacion = puntuacion
                bEstimado = (indiceMejor + 0.5) * pasoB
                mejorElipse = (x0 / escala, y0 / escala, semiejeA / escala, bEstimado / escala, float(np.degrees(angulo)), votos)

    return mejorElipse


def dibujarElipse(imagen, elipse, color, grosor=-1):
    """Dibuja una elipse (xc, yc, a, b, angulo, votos) sobre la imagen."""
    if elipse is None:
        return
    xc, yc, semiejeA, semiejeB, angulo, _ = elipse
    centro = (int(round(xc)), int(round(yc)))
    ejes = (max(1, int(round(semiejeA))), max(1, int(round(semiejeB))))
    cv2.ellipse(imagen, centro, ejes, angulo, 0, 360, color, grosor)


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
