import os
import cv2
import numpy as np


# --- Carga de datos, guardado y utilidades ---

def cargarImagenYgt(ruta_imagen, carpeta_mascaras, espejo=False):
    """Carga la imagen RGB y las máscaras binarias de referencia (disco y copa)."""
    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Buscar la máscara Ground Truth (.png) con el mismo nombre base que la imagen
    nombre_img = os.path.splitext(os.path.basename(ruta_imagen))[0]
    ruta_gt = os.path.join(carpeta_mascaras, f"{nombre_img}.png")
    gt = cv2.imread(ruta_gt, cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(f"No se pudo cargar la máscara Ground Truth: {ruta_gt}")

    # En REFUGE: 0 = fondo, 1 = anillo (rim), 2 = copa -> disco = (1 o 2), copa = 2
    gt_disco = (gt >= 1).astype(np.uint8)
    gt_copa = (gt == 2).astype(np.uint8)

    if espejo:
        img_rgb = cv2.flip(img_rgb, 1)
        gt_disco = cv2.flip(gt_disco, 1)
        gt_copa = cv2.flip(gt_copa, 1)

    return nombre_img, img_rgb, gt_disco, gt_copa


def guardarEjecucion(figuras, parametros=None, carpeta_base="ejecuciones"):
    """Guarda las figuras generadas y el resumen params.txt dentro de ejecuciones/<nombre>/."""
    partes = [str(parametros[k]) for k in ("imagen", "metodo_tag") if parametros and k in parametros]
    carpeta = os.path.join(carpeta_base, "_".join(partes) if partes else "ejecucion")
    os.makedirs(carpeta, exist_ok=True)

    for nombre_archivo, figura in figuras.items():
        if figura is not None:
            figura.savefig(os.path.join(carpeta, nombre_archivo), dpi=150, bbox_inches="tight")

    if parametros:
        with open(os.path.join(carpeta, "params.txt"), "w") as archivo:
            for clave, valor in parametros.items():
                archivo.write(f"{clave}: {valor}\n")

    print(f"Ejecución guardada en: {carpeta}")


def redondearSeguro(valor, decimales=4):
    """Redondea un número devolviendo None si es NaN o None."""
    return None if (valor is None or np.isnan(valor)) else round(float(valor), decimales)


# --- Corrección de iluminación (canal R, dentro del FOV) ---

def corregirIluminacionGaussFov(canal_r, sigma_fondo=150, umbral_fov=10):
    """Estima y resta el fondo de iluminación en el canal R sin contaminarse con el borde negro exterior."""
    # Separar el interior del ojo (FOV) del fondo negro exterior
    mascara_fov = canal_r > umbral_fov
    fov_float = mascara_fov.astype(np.float32)
    r_float = canal_r.astype(np.float32)

    # Convolución normalizada al FOV: al dividir por Gauss(fov), el negro exterior no oscurece el borde
    numerador = cv2.GaussianBlur(r_float * fov_float, (0, 0), sigmaX=sigma_fondo)
    denominador = cv2.GaussianBlur(fov_float, (0, 0), sigmaX=sigma_fondo)

    fondo = np.zeros_like(r_float)
    validos = denominador > 1e-3
    fondo[validos] = numerador[validos] / denominador[validos]

    # Restar el fondo estimado y centrar alrededor de 128 para seguir en rango uint8 (0..255)
    r_corregido = np.clip(r_float - fondo + 128.0, 0.0, 255.0)
    r_corregido[~mascara_fov] = 0.0

    fondo_vis = np.clip(fondo, 0.0, 255.0)
    fondo_vis[~mascara_fov] = 0.0

    return np.round(r_corregido).astype(np.uint8), np.round(fondo_vis).astype(np.uint8), mascara_fov


# --- Umbralización Otsu y limpieza morfológica ---

def calcularUmbralOtsu(imagen, mascara_valida):
    """Calcula el umbral automático de Otsu usando solo los píxeles marcados en mascara_valida."""
    pixeles = imagen[mascara_valida]
    datos = pixeles.reshape(-1, 1) if pixeles.size > 0 else imagen
    umbral, _ = cv2.threshold(datos, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(umbral)


def limpiarBordes(mascara_bin, centro_roi=None):
    """Elimina manchas pegadas a los bordes de la ROI, protegiendo siempre la región del centro."""
    num_regiones, etiquetas = cv2.connectedComponents(mascara_bin)
    if num_regiones <= 1:
        return mascara_bin

    # Buscar qué región contiene al centro de la ROI (o la más cercana si justo ahí hay un hueco)
    etiqueta_protegida = 0
    if centro_roi is not None:
        rx, ry = int(centro_roi[0]), int(centro_roi[1])
        if 0 <= ry < etiquetas.shape[0] and 0 <= rx < etiquetas.shape[1]:
            etiqueta_protegida = int(etiquetas[ry, rx])
        if etiqueta_protegida == 0:
            filas, cols = np.nonzero(etiquetas)
            if cols.size > 0:
                mas_cercano = int(np.argmin((cols - rx) ** 2 + (filas - ry) ** 2))
                etiqueta_protegida = int(etiquetas[filas[mas_cercano], cols[mas_cercano]])

    # Recoger las etiquetas de todas las regiones que tocan alguno de los 4 bordes de la ROI
    en_borde = np.unique(np.concatenate([
        etiquetas[0, :], etiquetas[-1, :], etiquetas[:, 0], etiquetas[:, -1],
    ]))

    limpia = mascara_bin.copy()
    for etiqueta in en_borde:
        if etiqueta != 0 and etiqueta != etiqueta_protegida:
            limpia[etiquetas == etiqueta] = 0

    return limpia if np.any(limpia) else mascara_bin


def componentePrincipal(mascara_bin):
    """Conserva únicamente la región blanca conectada de mayor área y borra islotes pequeños."""
    num_regiones, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(mascara_bin)
    if num_regiones <= 2:
        return mascara_bin

    # La etiqueta 0 es el fondo negro; buscamos la de mayor área a partir de la etiqueta 1
    areas = estadisticas[1:, cv2.CC_STAT_AREA]
    etiqueta_mayor = 1 + int(np.argmax(areas))
    return (etiquetas == etiqueta_mayor).astype(np.uint8)


# --- Preprocesado anti-sesgo para la copa ---

def seleccionarCanalCopa(roi_g, roi_b, canal_copa="GB"):
    """Devuelve el canal de intensidad para la copa: 'G', 'B' o la media 'GB'."""
    modo = canal_copa.upper()
    if modo == "G":
        return roi_g.copy()
    if modo == "B":
        return roi_b.copy()
    if modo == "GB":
        return np.round((roi_g.astype(np.float32) + roi_b.astype(np.float32)) * 0.5).astype(np.uint8)
    raise ValueError(f"CANAL_COPA no válido: {canal_copa!r}. Usa 'G', 'B' o 'GB'.")


def borrarVasosGrises(canal_gris, tam_cierre_vasos=25):
    """Aplica cierre morfológico en escala de grises para rellenar venas oscuras antes de Otsu."""
    if tam_cierre_vasos is None or tam_cierre_vasos <= 0:
        return canal_gris.copy()
    kernel_vasos = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre_vasos, tam_cierre_vasos))
    return cv2.morphologyEx(canal_gris, cv2.MORPH_CLOSE, kernel_vasos)


def quitarRampaEnMascara(canal_gris, mascara_disco):
    """Ajusta un plano inclinado dentro del disco y lo resta para igualar el brillo izquierda-derecha."""
    dentro = mascara_disco > 0
    filas, cols = np.nonzero(dentro)
    plano_en_disco = np.full(canal_gris.shape, np.nan, dtype=np.float32)

    if cols.size < 10:
        return canal_gris * mascara_disco, plano_en_disco, (0.0, 0.0, 0.0)

    # Ajustar plano a*(x - xc) + b*(y - yc) + c por mínimos cuadrados sobre los píxeles del disco
    xc, yc = float(cols.mean()), float(filas.mean())
    matriz = np.column_stack([cols - xc, filas - yc, np.ones_like(cols, dtype=np.float32)])
    intensidades = canal_gris[dentro].astype(np.float32)
    coef, _, _, _ = np.linalg.lstsq(matriz, intensidades, rcond=None)
    pendiente_x, pendiente_y, nivel_base = float(coef[0]), float(coef[1]), float(coef[2])

    # Evaluar el plano en toda la ROI y guardar su valor dentro del disco para poder visualizarlo
    malla_y, malla_x = np.mgrid[0:canal_gris.shape[0], 0:canal_gris.shape[1]]
    plano_inclinado = pendiente_x * (malla_x - xc) + pendiente_y * (malla_y - yc)
    plano_en_disco[dentro] = (plano_inclinado + nivel_base)[dentro]

    # Restar solo la inclinación y reescalar el interior del disco a 0..255 para Otsu
    corregida = canal_gris.astype(np.float32) - plano_inclinado
    min_val = float(corregida[dentro].min())
    max_val = float(corregida[dentro].max())
    if max_val - min_val < 1e-3:
        return canal_gris * mascara_disco, plano_en_disco, (pendiente_x, pendiente_y, nivel_base)

    salida = np.zeros_like(canal_gris, dtype=np.uint8)
    salida[dentro] = np.clip(
        np.round((corregida[dentro] - min_val) / (max_val - min_val) * 255.0),
        0, 255,
    ).astype(np.uint8)
    return salida, plano_en_disco, (pendiente_x, pendiente_y, nivel_base)


def preprocesarCanalCopa(roi_g, roi_b, mascara_disco, canal_copa="GB",
                         tam_cierre_vasos=25, quitar_rampa=True):
    """Prepara el canal de la copa (selección de canal, borrado de venas y sustracción de rampa)."""
    canal_base = seleccionarCanalCopa(roi_g, roi_b, canal_copa=canal_copa)
    canal_base_disco = canal_base * mascara_disco

    sin_vasos = borrarVasosGrises(canal_base, tam_cierre_vasos=tam_cierre_vasos)
    sin_vasos_disco = sin_vasos * mascara_disco

    sin_rampa, plano_en_disco, coefs_rampa = quitarRampaEnMascara(sin_vasos, mascara_disco)
    copa_preparada = sin_rampa if quitar_rampa else sin_vasos_disco

    return {
        "canal_base": canal_base,
        "canal_base_disco": canal_base_disco,
        "sin_vasos": sin_vasos,
        "sin_vasos_disco": sin_vasos_disco,
        "plano_en_disco": plano_en_disco,
        "coefs_rampa": coefs_rampa,
        "copa_preparada": copa_preparada,
    }


# --- Bordes binarios y Transformada de Hough para elipses ---

def extraerBordesBinarios(mascara_bin):
    """Extrae el contorno interior de 1 píxel restando la máscara erosionada a la original."""
    kernel_3 = np.ones((3, 3), np.uint8)
    return (mascara_bin - cv2.erode(mascara_bin, kernel_3)).astype(np.uint8)


def bordesGuiaMitadLimpia(bordes_bin, mascara_bin, usar_mitad_derecha=True):
    """Conserva la mitad del borde que mira al centro del ojo y la refleja para formar una guía simétrica."""
    _, cols_m = np.nonzero(mascara_bin)
    if cols_m.size == 0:
        return bordes_bin.copy(), bordes_bin.copy(), bordes_bin.shape[1] // 2

    # Cortar verticalmente por el centroide horizontal de la máscara
    x_corte = int(round(cols_m.mean()))
    bordes_mitad = bordes_bin.copy()
    if usar_mitad_derecha:
        bordes_mitad[:, :x_corte] = 0
    else:
        bordes_mitad[:, x_corte + 1:] = 0

    # Reflejar la mitad limpia respecto a la recta vertical x = x_corte
    bordes_guia = bordes_mitad.copy()
    filas_mitad, cols_mitad = np.nonzero(bordes_mitad)
    cols_reflejadas = 2 * x_corte - cols_mitad
    dentro_imagen = (cols_reflejadas >= 0) & (cols_reflejadas < bordes_bin.shape[1])
    bordes_guia[filas_mitad[dentro_imagen], cols_reflejadas[dentro_imagen]] = 1

    return bordes_mitad, bordes_guia, x_corte


def houghElipse(bordes_bin, escala=0.15, ratio_min=0.6, paso_b=1.5):
    """Ajusta la mejor elipse a unos bordes binarios mediante Hough (Xie & Ji, 2002)."""
    filas, cols = np.nonzero(bordes_bin)
    if cols.size < 10:
        return None

    # Reducir resolución y muestrear hasta 120 puntos para que el coste sea bajo
    puntos = np.unique(np.column_stack((np.round(cols * escala), np.round(filas * escala))), axis=0)
    if len(puntos) > 120:
        puntos = puntos[np.linspace(0, len(puntos) - 1, 120, dtype=int)]

    # Acotar la longitud del eje mayor (2a) según el tamaño aproximado del contorno
    tam_max = max(puntos[:, 0].max() - puntos[:, 0].min(), puntos[:, 1].max() - puntos[:, 1].min())
    eje_min, eje_max = max(6.0, tam_max * 0.55), tam_max * 1.15

    px, py = puntos[:, 0], puntos[:, 1]
    num_puntos = len(puntos)
    mejor_votos = -1
    mejor_elipse = None

    # Probar pares de puntos (i, j) como extremos candidatos del eje mayor de la elipse
    for i in range(num_puntos - 1):
        distancias = np.hypot(px[i + 1:] - px[i], py[i + 1:] - py[i])

        for desplaz in np.where((distancias >= eje_min) & (distancias <= eje_max))[0]:
            j = i + 1 + desplaz
            semieje_a = 0.5 * distancias[desplaz]
            x0, y0 = 0.5 * (px[i] + px[j]), 0.5 * (py[i] + py[j])
            angulo = np.arctan2(py[j] - py[i], px[j] - px[i])
            cos_a, sen_a = np.cos(angulo), np.sin(angulo)

            # Girar todos los puntos de borde al sistema de ejes de la elipse candidata
            rx, ry = px - x0, py - y0
            coord_u = rx * cos_a + ry * sen_a
            coord_v = -rx * sen_a + ry * cos_a

            # Despejar el semieje menor b que haría pasar la elipse por cada punto de borde
            u2_entre_a2 = (coord_u * coord_u) / (semieje_a * semieje_a)
            validos = u2_entre_a2 < 0.99
            if not np.any(validos):
                continue

            valores_b = np.sqrt((coord_v[validos] ** 2) / (1.0 - u2_entre_a2[validos]))
            b_validos = valores_b[(valores_b >= ratio_min * semieje_a) & (valores_b <= semieje_a * 1.05)]
            if b_validos.size == 0:
                continue

            # Acumulador 1D: buscar qué valor de b recibe más votos de los puntos de borde
            votos_por_b = np.bincount(np.floor(b_validos / paso_b).astype(np.int32))
            indice_mejor = int(np.argmax(votos_por_b))
            votos = int(votos_por_b[indice_mejor])

            if votos > mejor_votos:
                mejor_votos = votos
                b_estimado = (indice_mejor + 0.5) * paso_b
                mejor_elipse = (
                    x0 / escala, y0 / escala,
                    semieje_a / escala, b_estimado / escala,
                    float(np.degrees(angulo)), votos,
                )

    return mejor_elipse


def houghElipsePonderadaCentro(bordes_bin, centro_ref, radio_ref, sigma_rel=0.25,
                               escala=0.15, ratio_min=0.6, paso_b=1.5):
    """Igual que houghElipse, pero pondera los votos según la cercanía del centro a centro_ref."""
    filas, cols = np.nonzero(bordes_bin)
    if cols.size < 10:
        return None

    # Reducir resolución y muestrear hasta 120 puntos para mantener el mismo coste que houghElipse
    puntos = np.unique(np.column_stack((np.round(cols * escala), np.round(filas * escala))), axis=0)
    if len(puntos) > 120:
        puntos = puntos[np.linspace(0, len(puntos) - 1, 120, dtype=int)]

    tam_max = max(puntos[:, 0].max() - puntos[:, 0].min(), puntos[:, 1].max() - puntos[:, 1].min())
    eje_min, eje_max = max(6.0, tam_max * 0.55), tam_max * 1.15

    px, py = puntos[:, 0], puntos[:, 1]
    num_puntos = len(puntos)
    cx_ref_esc, cy_ref_esc = centro_ref[0] * escala, centro_ref[1] * escala
    radio_ref_esc = max(1.0, radio_ref * escala)

    mejor_puntuacion = -1.0
    mejor_elipse = None

    for i in range(num_puntos - 1):
        distancias = np.hypot(px[i + 1:] - px[i], py[i + 1:] - py[i])

        for desplaz in np.where((distancias >= eje_min) & (distancias <= eje_max))[0]:
            j = i + 1 + desplaz
            semieje_a = 0.5 * distancias[desplaz]
            x0, y0 = 0.5 * (px[i] + px[j]), 0.5 * (py[i] + py[j])
            angulo = np.arctan2(py[j] - py[i], px[j] - px[i])
            cos_a, sen_a = np.cos(angulo), np.sin(angulo)

            rx, ry = px - x0, py - y0
            coord_u = rx * cos_a + ry * sen_a
            coord_v = -rx * sen_a + ry * cos_a

            u2_entre_a2 = (coord_u * coord_u) / (semieje_a * semieje_a)
            validos = u2_entre_a2 < 0.99
            if not np.any(validos):
                continue

            valores_b = np.sqrt((coord_v[validos] ** 2) / (1.0 - u2_entre_a2[validos]))
            b_validos = valores_b[(valores_b >= ratio_min * semieje_a) & (valores_b <= semieje_a * 1.05)]
            if b_validos.size == 0:
                continue

            votos_por_b = np.bincount(np.floor(b_validos / paso_b).astype(np.int32))
            indice_mejor = int(np.argmax(votos_por_b))
            votos = int(votos_por_b[indice_mejor])

            # Penalizar suavemente las elipses cuyo centro se aleje del centro del disco
            dist_rel = np.hypot(x0 - cx_ref_esc, y0 - cy_ref_esc) / radio_ref_esc
            peso_centro = float(np.exp(-0.5 * (dist_rel / sigma_rel) ** 2))
            puntuacion = votos * peso_centro

            if puntuacion > mejor_puntuacion:
                mejor_puntuacion = puntuacion
                b_estimado = (indice_mejor + 0.5) * paso_b
                mejor_elipse = (
                    x0 / escala, y0 / escala,
                    semieje_a / escala, b_estimado / escala,
                    float(np.degrees(angulo)), votos,
                )

    return mejor_elipse


def dibujarElipse(imagen, elipse, color, grosor=-1):
    """Dibuja una elipse (xc, yc, a, b, angulo, votos) sobre la imagen indicada."""
    if elipse is None:
        return
    xc, yc, semieje_a, semieje_b, angulo, _ = elipse
    centro = (int(round(xc)), int(round(yc)))
    ejes = (max(1, int(round(semieje_a))), max(1, int(round(semieje_b))))
    cv2.ellipse(imagen, centro, ejes, angulo, 0, 360, color, grosor)
