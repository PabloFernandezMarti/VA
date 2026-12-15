import json
import os
import cv2
import numpy as np


'''Carga la imagen en RGB y las mascaras de referencia del disco y la copa.'''
def cargarImagenYgt(rutaImagen, carpetaMascaras, espejo=False):
    imgBgr = cv2.imread(rutaImagen)
    if imgBgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {rutaImagen}")
    # OpenCV lee en BGR, lo pasamos a RGB para trabajar y visualizar bien
    imgRgb = cv2.cvtColor(imgBgr, cv2.COLOR_BGR2RGB)

    nombreImg = os.path.splitext(os.path.basename(rutaImagen))[0]
    rutaGt = os.path.join(carpetaMascaras, f"{nombreImg}.png")
    gt = cv2.imread(rutaGt, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"No se pudo cargar la mascara Ground Truth: {rutaGt}")

    # En REFUGE: 0 es fondo, 1 es anillo (rim) y 2 es copa
    gtDisco = (gt >= 1).astype(np.uint8)
    gtCopa = (gt == 2).astype(np.uint8)

    # Si activamos espejo, volteamos horizontalmente imagen y mascaras
    if espejo:
        imgRgb = cv2.flip(imgRgb, 1)
        gtDisco = cv2.flip(gtDisco, 1)
        gtCopa = cv2.flip(gtCopa, 1)

    return nombreImg, imgRgb, gtDisco, gtCopa


'''Guarda las figuras generadas y un archivo params.txt con los datos de la ejecucion.'''
def guardarEjecucion(figuras, parametros=None, carpetaBase="ejecuciones"):
    partes = [str(parametros[k]) for k in ("imagen", "metodo_tag") if parametros and k in parametros]
    carpeta = os.path.join(carpetaBase, "_".join(partes) if partes else "ejecucion")
    os.makedirs(carpeta, exist_ok=True)

    for nombreArchivo, figura in figuras.items():
        if figura is not None:
            figura.savefig(os.path.join(carpeta, nombreArchivo), dpi=150, bbox_inches="tight")

    # Guardamos los parametros y resultados en texto plano para poder revisarlos luego
    if parametros:
        with open(os.path.join(carpeta, "params.txt"), "w") as archivo:
            for clave, valor in parametros.items():
                archivo.write(f"{clave}: {valor}\n")

    print(f"Ejecucion guardada en: {carpeta}")


'''Lee el archivo index.json del dataset y devuelve las etiquetas de cada imagen.'''
def cargarEtiquetasIndice(rutaIndex):
    if not rutaIndex or not os.path.exists(rutaIndex):
        return {}
    with open(rutaIndex, encoding="utf-8") as archivo:
        datos = json.load(archivo)
    return {
        clave: valor
        for clave, valor in datos.items()
        if isinstance(valor, dict) and "label" in valor
    }


'''Redondea un numero devolviendo None si viene vacio o como NaN.'''
def redondearSeguro(valor, decimales=4):
    return None if (valor is None or np.isnan(valor)) else round(float(valor), decimales)


'''Estima y resta el fondo de iluminacion en el canal R usando solo el interior del ojo (FOV).'''
def corregirIluminacionGaussFov(canalR, sigmaFondo=150, umbralFov=10):
    # Separamos el interior del ojo del borde negro exterior
    mascaraFov = canalR > umbralFov
    fovFloat = mascaraFov.astype(np.float32)
    rFloat = canalR.astype(np.float32)

    # Dividimos el suavizado de la imagen entre el suavizado de la mascara para evitar halos en el borde
    numerador = cv2.GaussianBlur(rFloat * fovFloat, (0, 0), sigmaX=sigmaFondo)
    denominador = cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=sigmaFondo)

    fondo = np.zeros_like(rFloat)
    validos = denominador > 1e-3
    fondo[validos] = numerador[validos] / denominador[validos]

    # Restamos el fondo y centramos en 128 para mantener el rango 0..255
    rCorregido = np.clip(rFloat - fondo + 128.0, 0.0, 255.0)
    rCorregido[~mascaraFov] = 0.0

    fondoVis = np.clip(fondo, 0.0, 255.0)
    fondoVis[~mascaraFov] = 0.0

    return np.round(rCorregido).astype(np.uint8), np.round(fondoVis).astype(np.uint8), mascaraFov


'''Localiza el disco optico mediante Diferencia de Gaussianas (DoG) dentro del FOV.'''
def localizarDiscoDogFov(canalGr, mascaraFov, sigmaDisco=50, sigmaFondo=150,
                         margenFov=60, factorEscala=4):
    alto, ancho = canalGr.shape[:2]
    escala = max(1, int(factorEscala))
    anchoReducido = max(16, ancho // escala)
    altoReducido = max(16, alto // escala)

    # Reducimos la imagen a 1/4 para acelerar el filtrado con sigmas grandes
    grReducido = cv2.resize(canalGr.astype(np.float32), (anchoReducido, altoReducido), interpolation=cv2.INTER_AREA)
    fovReducido = cv2.resize(mascaraFov.astype(np.uint8), (anchoReducido, altoReducido), interpolation=cv2.INTER_NEAREST) > 0
    fovFloat = fovReducido.astype(np.float32)

    sigma1 = float(sigmaDisco) / escala
    sigma2 = float(sigmaFondo) / escala
    peso1 = np.maximum(cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=sigma1), 1e-6)
    peso2 = np.maximum(cv2.GaussianBlur(fovFloat, (0, 0), sigmaX=sigma2), 1e-6)

    # Restamos el desenfoque ancho (mesetas de luz) al desenfoque del disco para quedarnos solo con el disco
    gaussDisco = cv2.GaussianBlur(grReducido * fovFloat, (0, 0), sigmaX=sigma1) / peso1
    gaussMeseta = cv2.GaussianBlur(grReducido * fovFloat, (0, 0), sigmaX=sigma2) / peso2
    mapaDog = gaussDisco - gaussMeseta

    # Encogemos el FOV para ignorar reflejos pegados al borde circular del ojo
    tamMargen = max(1, int(round(margenFov / escala)))
    kernelMargen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tamMargen + 1, 2 * tamMargen + 1))
    fovInterior = cv2.erode(fovReducido.astype(np.uint8), kernelMargen) > 0
    mascaraBusqueda = fovInterior if np.any(fovInterior) else fovReducido

    # Buscamos el pico maximo y devolvemos sus coordenadas a la resolucion original
    mapaBusqueda = np.where(mascaraBusqueda, mapaDog, -1e9).astype(np.float32)
    _, _, _, (cxRed, cyRed) = cv2.minMaxLoc(mapaBusqueda)
    cx = int(np.clip(round((cxRed + 0.5) * escala), 0, ancho - 1))
    cy = int(np.clip(round((cyRed + 0.5) * escala), 0, alto - 1))

    # Reescalamos la parte positiva del mapa DoG para poder mostrarlo en las graficas
    mapaVisRed = np.where(fovReducido, np.maximum(mapaDog, 0.0), 0.0).astype(np.float32)
    mapaVis = cv2.resize(mapaVisRed, (ancho, alto), interpolation=cv2.INTER_LINEAR)
    mapaVis[~mascaraFov] = 0.0
    return (cx, cy), mapaVis


'''Calcula el umbral automatico de Otsu usando unicamente los pixeles marcados en la mascara.'''
def calcularUmbralOtsu(imagen, mascaraValida, percentilTecho=None):
    pixeles = imagen[mascaraValida]
    # Si se indica un percentil techo (ej. 90), saturamos los picos mas brillantes antes de Otsu
    if percentilTecho is not None and pixeles.size > 0:
        techo = np.percentile(pixeles, percentilTecho)
        pixeles = np.minimum(pixeles, techo).astype(imagen.dtype)
    datos = pixeles.reshape(-1, 1) if pixeles.size > 0 else imagen
    umbral, _ = cv2.threshold(datos, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


'''Elimina regiones pegadas a los bordes de la ROI sin borrar la region que contiene al centro.'''
def limpiarBordes(mascaraBin, centroRoi=None):
    numRegiones, etiquetas = cv2.connectedComponents(mascaraBin)
    if numRegiones <= 1:
        return mascaraBin

    # Identificamos la region del centro (o la mas cercana si justo en el centro hay un hueco)
    etiquetaProtegida = 0
    if centroRoi is not None:
        rx, ry = int(centroRoi[0]), int(centroRoi[1])
        if 0 <= ry < etiquetas.shape[0] and 0 <= rx < etiquetas.shape[1]:
            etiquetaProtegida = int(etiquetas[ry, rx])
        if etiquetaProtegida == 0:
            filas, cols = np.nonzero(etiquetas)
            if cols.size > 0:
                masCercano = int(np.argmin((cols - rx) ** 2 + (filas - ry) ** 2))
                etiquetaProtegida = int(etiquetas[filas[masCercano], cols[masCercano]])

    # Recogemos las etiquetas que tocan cualquiera de los cuatro lados de la ROI
    enBorde = np.unique(np.concatenate([
        etiquetas[0, :], etiquetas[-1, :], etiquetas[:, 0], etiquetas[:, -1],
    ]))

    limpia = mascaraBin.copy()
    for etiqueta in enBorde:
        if etiqueta != 0 and etiqueta != etiquetaProtegida:
            limpia[etiquetas == etiqueta] = 0

    return limpia if np.any(limpia) else mascaraBin


'''Conserva unicamente la region blanca de mayor area y elimina islotes sueltos.'''
def componentePrincipal(mascaraBin):
    numRegiones, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(mascaraBin)
    if numRegiones <= 2:
        return mascaraBin

    # La etiqueta 0 corresponde al fondo, asi que miramos desde la 1 en adelante
    areas = estadisticas[1:, cv2.CC_STAT_AREA]
    etiquetaMayor = 1 + int(np.argmax(areas))
    return (etiquetas == etiquetaMayor).astype(np.uint8)


'''Calcula la envolvente convexa (Convex Hull) de una mascara para rellenar muescas de vasos.'''
def envolventeConvexaMascara(mascaraBin, mascaraLimite=None):
    filas, cols = np.nonzero(mascaraBin)
    if cols.size < 3:
        return mascaraBin.copy()

    # Calculamos el poligono convexo minimo que rodea los pixeles blancos y lo rellenamos
    puntos = np.column_stack([cols, filas]).astype(np.int32)
    poligono = cv2.convexHull(puntos)
    envolvente = np.zeros_like(mascaraBin, dtype=np.uint8)
    cv2.fillConvexPoly(envolvente, poligono, 1)

    # Recortamos con la mascara limite (el disco) para que la copa no se salga nunca
    if mascaraLimite is not None:
        envolvente = (envolvente & (mascaraLimite > 0).astype(np.uint8)).astype(np.uint8)
    return envolvente


'''Devuelve el canal elegido para segmentar la copa: verde (G), azul (B) o su media (GB).'''
def seleccionarCanalCopa(roiG, roiB, canalCopa="GB"):
    modo = canalCopa.upper()
    if modo == "G":
        return roiG.copy()
    if modo == "B":
        return roiB.copy()
    if modo == "GB":
        return np.round((roiG.astype(np.float32) + roiB.astype(np.float32)) * 0.5).astype(np.uint8)
    raise ValueError(f"CANAL_COPA no valido: {canalCopa!r}. Usa 'G', 'B' o 'GB'.")


'''Aplica un cierre morfologico en escala de grises para rellenar las venas oscuras.'''
def borrarVasosGrises(canalGris, tamCierreVasos=25):
    if tamCierreVasos is None or tamCierreVasos <= 0:
        return canalGris.copy()
    kernelVasos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tamCierreVasos, tamCierreVasos))
    return cv2.morphologyEx(canalGris, cv2.MORPH_CLOSE, kernelVasos)


'''Ajusta un plano inclinado de brillo dentro del disco y lo resta para equilibrar ambos lados.'''
def quitarRampaEnMascara(canalGris, mascaraDisco):
    dentro = mascaraDisco > 0
    filas, cols = np.nonzero(dentro)
    planoEnDisco = np.full(canalGris.shape, np.nan, dtype=np.float32)

    if cols.size < 10:
        return canalGris * mascaraDisco, planoEnDisco, (0.0, 0.0, 0.0)

    # Ajustamos un plano a*(x - xc) + b*(y - yc) + c por minimos cuadrados dentro del disco
    xc, yc = float(cols.mean()), float(filas.mean())
    matriz = np.column_stack([cols - xc, filas - yc, np.ones_like(cols, dtype=np.float32)])
    intensidades = canalGris[dentro].astype(np.float32)
    coef, _, _, _ = np.linalg.lstsq(matriz, intensidades, rcond=None)
    pendienteX, pendienteY, nivelBase = float(coef[0]), float(coef[1]), float(coef[2])

    mallaY, mallaX = np.mgrid[0:canalGris.shape[0], 0:canalGris.shape[1]]
    planoInclinado = pendienteX * (mallaX - xc) + pendienteY * (mallaY - yc)
    planoEnDisco[dentro] = (planoInclinado + nivelBase)[dentro]

    # Restamos solo la pendiente y reescalamos el interior del disco al rango 0..255
    corregida = canalGris.astype(np.float32) - planoInclinado
    minVal = float(corregida[dentro].min())
    maxVal = float(corregida[dentro].max())
    if maxVal - minVal < 1e-3:
        return canalGris * mascaraDisco, planoEnDisco, (pendienteX, pendienteY, nivelBase)

    salida = np.zeros_like(canalGris, dtype=np.uint8)
    salida[dentro] = np.clip(
        np.round((corregida[dentro] - minVal) / (maxVal - minVal) * 255.0),
        0, 255,
    ).astype(np.uint8)
    return salida, planoEnDisco, (pendienteX, pendienteY, nivelBase)


'''Ejecuta el preprocesado de la copa: seleccion de canal, borrado de vasos y eliminacion de rampa.'''
def preprocesarCanalCopa(roiG, roiB, mascaraDisco, canalCopa="GB", tamCierreVasos=25):
    canalBase = seleccionarCanalCopa(roiG, roiB, canalCopa=canalCopa)
    canalBaseDisco = canalBase * mascaraDisco

    sinVasos = borrarVasosGrises(canalBase, tamCierreVasos=tamCierreVasos)
    sinVasosDisco = sinVasos * mascaraDisco

    sinRampa, planoEnDisco, coefsRampa = quitarRampaEnMascara(sinVasos, mascaraDisco)

    return {
        "canal_base": canalBase,
        "canal_base_disco": canalBaseDisco,
        "sin_vasos": sinVasos,
        "sin_vasos_disco": sinVasosDisco,
        "plano_en_disco": planoEnDisco,
        "coefs_rampa": coefsRampa,
        "copa_preparada": sinRampa,
    }


'''Extrae el contorno de 1 pixel de una mascara binaria restandole su erosion.'''
def extraerBordesBinarios(mascaraBin):
    kernel3 = np.ones((3, 3), np.uint8)
    return (mascaraBin - cv2.erode(mascaraBin, kernel3)).astype(np.uint8)


'''Selecciona la mitad limpia del contorno orientada al centro del ojo y la refleja en espejo.'''
def bordesGuiaMitadLimpia(bordesBin, mascaraBin, usarMitadDerecha=True):
    _, colsMascara = np.nonzero(mascaraBin)
    if colsMascara.size == 0:
        return bordesBin.copy(), bordesBin.copy(), bordesBin.shape[1] // 2

    # Dividimos el contorno verticalmente por el centroide horizontal de la mascara
    xCorte = int(round(colsMascara.mean()))
    bordesMitad = bordesBin.copy()
    if usarMitadDerecha:
        bordesMitad[:, :xCorte] = 0
    else:
        bordesMitad[:, xCorte + 1:] = 0

    # Reflejamos los pixeles de esa mitad respecto al eje vertical x = xCorte
    bordesGuia = bordesMitad.copy()
    filasMitad, colsMitad = np.nonzero(bordesMitad)
    colsReflejadas = 2 * xCorte - colsMitad
    dentroImagen = (colsReflejadas >= 0) & (colsReflejadas < bordesBin.shape[1])
    bordesGuia[filasMitad[dentroImagen], colsReflejadas[dentroImagen]] = 1

    return bordesMitad, bordesGuia, xCorte


'''Ajusta una elipse a unos bordes binarios mediante la Transformada de Hough (Xie y Ji).'''
def houghElipse(bordesBin, escala=0.15, ratioMin=0.6, pasoB=1.5):
    filas, cols = np.nonzero(bordesBin)
    if cols.size < 10:
        return None

    # Reducimos resolucion y limitamos a 120 puntos para que el calculo sea rapido
    puntos = np.unique(np.column_stack((np.round(cols * escala), np.round(filas * escala))), axis=0)
    if len(puntos) > 120:
        puntos = puntos[np.linspace(0, len(puntos) - 1, 120, dtype=int)]

    # Acotamos el tamaño permitido del eje mayor segun el tamaño del contorno
    tamMax = max(puntos[:, 0].max() - puntos[:, 0].min(), puntos[:, 1].max() - puntos[:, 1].min())
    ejeMin, ejeMax = max(6.0, tamMax * 0.55), tamMax * 1.15

    px, py = puntos[:, 0], puntos[:, 1]
    numPuntos = len(puntos)
    mejorVotos = -1
    mejorElipse = None

    # Probamos pares de puntos como extremos candidatos del eje mayor
    for i in range(numPuntos - 1):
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

            if votos > mejorVotos:
                mejorVotos = votos
                bEstimado = (indiceMejor + 0.5) * pasoB
                mejorElipse = (
                    x0 / escala, y0 / escala,
                    semiejeA / escala, bEstimado / escala,
                    float(np.degrees(angulo)), votos,
                )

    return mejorElipse


'''Variante de Hough para elipses que premia centros cercanos a un centro de referencia.'''
def houghElipsePonderadaCentro(bordesBin, centroRef, radioRef, sigmaRel=0.25,
                               escala=0.15, ratioMin=0.6, pasoB=1.5):
    filas, cols = np.nonzero(bordesBin)
    if cols.size < 10:
        return None

    puntos = np.unique(np.column_stack((np.round(cols * escala), np.round(filas * escala))), axis=0)
    if len(puntos) > 120:
        puntos = puntos[np.linspace(0, len(puntos) - 1, 120, dtype=int)]

    tamMax = max(puntos[:, 0].max() - puntos[:, 0].min(), puntos[:, 1].max() - puntos[:, 1].min())
    ejeMin, ejeMax = max(6.0, tamMax * 0.55), tamMax * 1.15

    px, py = puntos[:, 0], puntos[:, 1]
    numPuntos = len(puntos)
    cxRefEsc, cyRefEsc = centroRef[0] * escala, centroRef[1] * escala
    radioRefEsc = max(1.0, radioRef * escala)

    mejorPuntuacion = -1.0
    mejorElipse = None

    for i in range(numPuntos - 1):
        distancias = np.hypot(px[i + 1:] - px[i], py[i + 1:] - py[i])

        for desplaz in np.where((distancias >= ejeMin) & (distancias <= ejeMax))[0]:
            j = i + 1 + desplaz
            semiejeA = 0.5 * distancias[desplaz]
            x0, y0 = 0.5 * (px[i] + px[j]), 0.5 * (py[i] + py[j])
            angulo = np.arctan2(py[j] - py[i], px[j] - px[i])
            cosA, senA = np.cos(angulo), np.sin(angulo)

            rx, ry = px - x0, py - y0
            coordU = rx * cosA + ry * senA
            coordV = -rx * senA + ry * cosA

            u2EntreA2 = (coordU * coordU) / (semiejeA * semiejeA)
            validos = u2EntreA2 < 0.99
            if not np.any(validos):
                continue

            valoresB = np.sqrt((coordV[validos] ** 2) / (1.0 - u2EntreA2[validos]))
            bValidos = valoresB[(valoresB >= ratioMin * semiejeA) & (valoresB <= semiejeA * 1.05)]
            if bValidos.size == 0:
                continue

            votosPorB = np.bincount(np.floor(bValidos / pasoB).astype(np.int32))
            indiceMejor = int(np.argmax(votosPorB))
            votos = int(votosPorB[indiceMejor])

            # Multiplicamos los votos por un peso gaussiano que baja si el centro se aleja del disco
            distRel = np.hypot(x0 - cxRefEsc, y0 - cyRefEsc) / radioRefEsc
            pesoCentro = float(np.exp(-0.5 * (distRel / sigmaRel) ** 2))
            puntuacion = votos * pesoCentro

            if puntuacion > mejorPuntuacion:
                mejorPuntuacion = puntuacion
                bEstimado = (indiceMejor + 0.5) * pasoB
                mejorElipse = (
                    x0 / escala, y0 / escala,
                    semiejeA / escala, bEstimado / escala,
                    float(np.degrees(angulo)), votos,
                )

    return mejorElipse


'''Dibuja una elipse en formato (xc, yc, a, b, angulo, votos) sobre la imagen indicada.'''
def dibujarElipse(imagen, elipse, color, grosor=-1):
    if elipse is None:
        return
    xc, yc, semiejeA, semiejeB, angulo, _ = elipse
    centro = (int(round(xc)), int(round(yc)))
    ejes = (max(1, int(round(semiejeA))), max(1, int(round(semiejeB))))
    cv2.ellipse(imagen, centro, ejes, angulo, 0, 360, color, grosor)


'''Aplica un cierre morfologico 1D a un perfil radial para rellenar caidas estrechas de venas.'''
def cierre1D(perfil, tamKernel=11):
    if tamKernel is None or tamKernel <= 1:
        return perfil.astype(np.float32).copy()
    columna = perfil.reshape(-1, 1).astype(np.float32)
    kernel = np.ones((tamKernel, 1), np.uint8)
    return cv2.morphologyEx(columna, cv2.MORPH_CLOSE, kernel).ravel()


'''Muestrea perfiles de color RGB desde el centro del disco hasta su borde en la mitad limpia.'''
def muestrearPerfilesRadiales(roiRgb, mascaraDisco, elipseDisco, usarMitadDerecha=True,
                              numRadios=9, anguloMax=80, numMuestras=80):
    xc, yc, semiejeA, semiejeB, _, _ = elipseDisco
    alto, ancho = roiRgb.shape[:2]

    # Lanzamos los radios hacia el lado que mira al centro del ojo evitando los +-90 grados
    if usarMitadDerecha:
        angulosGrados = np.linspace(-anguloMax, anguloMax, numRadios)
    else:
        angulosGrados = np.linspace(180 - anguloMax, 180 + anguloMax, numRadios)

    rNorm = np.linspace(0.0, 1.0, numMuestras, dtype=np.float32)
    longitudBusqueda = int(max(semiejeA, semiejeB) * 1.4) + 2
    pasos = np.arange(0, longitudBusqueda)

    perfiles = []
    for angDeg in angulosGrados:
        rad = np.deg2rad(angDeg)
        dx, dy = float(np.cos(rad)), float(np.sin(rad))

        # Buscamos hasta donde llega la mascara del disco a lo largo de esta direccion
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


'''Encuentra el borde de la copa en un perfil radial leyendo desde el rim hacia el centro.'''
def detectarRadioCopaEnPerfil(rNorm, perfilR, perfilG, perfilB, tamCierre1d=11,
                              fraccionSalto=0.30, zonaRim=(0.78, 0.92), zonaCopa=(0.0, 0.40)):
    # Rellenamos valles de venas con cierre 1D y suavizamos replicando los extremos
    filtro = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32)
    filtro /= filtro.sum()
    rLimpio = np.convolve(np.pad(cierre1D(perfilR, tamCierre1d), 2, mode="edge"), filtro, mode="valid")
    gLimpio = np.convolve(np.pad(cierre1D(perfilG, tamCierre1d), 2, mode="edge"), filtro, mode="valid")
    bLimpio = np.convolve(np.pad(cierre1D(perfilB, tamCierre1d), 2, mode="edge"), filtro, mode="valid")

    # Usamos la media de G y B porque caen mucho al pasar de la copa palida al rim anaranjado
    gbLimpio = 0.5 * (gLimpio + bLimpio)

    mascaraRim = (rNorm >= zonaRim[0]) & (rNorm <= zonaRim[1])
    mascaraCopa = (rNorm >= zonaCopa[0]) & (rNorm <= zonaCopa[1])
    nivelRim = float(np.median(gbLimpio[mascaraRim]))
    nivelCopa = float(np.max(gbLimpio[mascaraCopa]))

    if nivelCopa - nivelRim < 1e-4:
        radioRel = 0.50
        umbral = nivelRim
    else:
        umbral = nivelRim + fraccionSalto * (nivelCopa - nivelRim)
        radioRel = 0.35
        # Avanzamos desde fuera hacia el centro para no cortarnos antes por una vena interna
        for idx in np.where(rNorm <= 0.90)[0][::-1]:
            if gbLimpio[idx] >= umbral:
                radioRel = float(rNorm[idx])
                break

    return {
        "radio_rel": radioRel,
        "R_limpio": rLimpio,
        "G_limpio": gLimpio,
        "B_limpio": bLimpio,
        "GB_limpio": gbLimpio,
        "nivel_rim": nivelRim,
        "nivel_copa": nivelCopa,
        "umbral": umbral,
    }


'''Segmenta la copa mediante perfiles radiales RGB y construye su elipse escalando la del disco.'''
def detectarCopaPerfilesRadiales(roiRgb, mascaraDisco, elipseDisco, usarMitadDerecha=True,
                                 numRadios=9, anguloMax=80, tamCierre1d=11, fraccionSalto=0.30):
    mascaraCopa = np.zeros_like(mascaraDisco, dtype=np.uint8)
    if elipseDisco is None:
        return {
            "elipse_copa": None,
            "mascara_copa": mascaraCopa,
            "ratio_mediana": np.nan,
            "ratio_media": np.nan,
            "perfiles": [],
            "lado_radios": "derecha" if usarMitadDerecha else "izquierda",
        }

    xc, yc, semiejeA, semiejeB, anguloDisco, _ = elipseDisco
    perfiles = muestrearPerfilesRadiales(
        roiRgb, mascaraDisco, elipseDisco,
        usarMitadDerecha=usarMitadDerecha,
        numRadios=numRadios,
        anguloMax=anguloMax,
    )

    # Detectamos el punto de corte en cada uno de los radios muestreados
    radiosRel = []
    for perfil in perfiles:
        det = detectarRadioCopaEnPerfil(
            perfil["r_norm"], perfil["R"], perfil["G"], perfil["B"],
            tamCierre1d=tamCierre1d, fraccionSalto=fraccionSalto,
        )
        perfil.update(det)
        distCopa = perfil["radio_rel"] * perfil["radio_disco"]
        perfil["x_copa"] = float(xc + distCopa * perfil["dx"])
        perfil["y_copa"] = float(yc + distCopa * perfil["dy"])
        radiosRel.append(perfil["radio_rel"])

    # Tomamos la mediana para que un radio afectado por una vena no distorsione el resultado
    ratioMediana = float(np.median(radiosRel)) if radiosRel else 0.50
    ratioMedia = float(np.mean(radiosRel)) if radiosRel else 0.50

    elipseCopa = (
        xc, yc,
        semiejeA * ratioMediana,
        semiejeB * ratioMediana,
        anguloDisco,
        len(radiosRel),
    )
    dibujarElipse(mascaraCopa, elipseCopa, 1, grosor=-1)

    return {
        "elipse_copa": elipseCopa,
        "mascara_copa": mascaraCopa,
        "ratio_mediana": ratioMediana,
        "ratio_media": ratioMedia,
        "perfiles": perfiles,
        "lado_radios": "derecha" if usarMitadDerecha else "izquierda",
    }
