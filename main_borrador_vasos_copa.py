import cv2
import numpy as np
import matplotlib.pyplot as plt

from auxiliares import (
    bordesGuiaMitadLimpia,
    calcularUmbralOtsu,
    cargarImagenYgt,
    componentePrincipal,
    corregirIluminacionGaussFov,
    dibujarElipse,
    extraerBordesBinarios,
    guardarEjecucion,
    houghElipse,
    houghElipsePonderadaCentro,
    limpiarBordes,
    preprocesarCanalCopa,
    redondearSeguro,
)
from metricas import evaluarLocalizacion, evaluarSegmentacion
from visualizacion import crearFiguras, imprimirGuiaMetricas, imprimirSeccion, imprimirTabla


# --- Configuración general (BORRADOR: COPA CON MAPA DE DENSIDAD DE VENAS) ---

RUTA_IMAGEN = "./VA_P2_Public_Dataset/Images/n0349.jpg"
CARPETA_MASCARAS = "./VA_P2_Public_Dataset/Masks"
CARPETA_SALIDA = "ejecuciones"
ETIQUETA_METODO = "borrador_copa_densidad_vasos"

ESPEJO_HORIZONTAL = False     # Simula un ojo reflejado (disco en el lado opuesto)
SIGMA_GAUSS = 50              # Suavizado para localizar el brillo máximo del disco
SIGMA_FONDO = 150             # Sigma grande para estimar la iluminación de fondo en R
UMBRAL_FOV = 10               # Umbral en canal R para separar la retina del negro exterior
TAM_ROI = 600
TAM_APERTURA = 15
TAM_CIERRE = 50
TOLERANCIA_FRONTERA_PX = 5.0  # Tolerancia (px) para el Boundary F1-score (BF-score)

# Parámetros específicos para la copa
CANAL_COPA = "GB"             # Canal para la copa: "G", "B" o "GB" (media de G y B)
TAM_CIERRE_VASOS = 25         # Cierre morfológico en grises antes de Otsu para borrar venas (0 = desactivado)
QUITAR_RAMPA_COPA = True      # Resta un plano lineal en el disco para igualar brillo izq-der
ESPEJO_COPA = False           # False = Hough usa el contorno completo de la copa sin reflejar
USAR_HOUGH_CENTRO_COPA = True # True = usa houghElipsePonderadaCentro; False = usa houghElipse normal
SIGMA_CENTRO_COPA = 0.25      # Anchura del peso por cercanía al centro del disco (en radios de disco)

# Parámetros nuevos: mapa de densidad de venas dentro del disco (Black-Hat en G + suavizado)
PESO_DENSIDAD_VASOS = 0.20    # Peso de la densidad vascular al combinar con copa_preparada (0.0 = desactivado)
TAM_BHAT_VASOS = 25           # Diámetro del elemento estructurante Black-Hat para resaltar venas oscuras
SIGMA_DENSIDAD_VASOS = 20     # Sigma Gaussiano para convertir venas en un mapa de densidad local
TAM_EROSION_DISCO_VASOS = 35  # Erosión del disco para ignorar vasos que ya salen por el borde exterior


# --- Mapa de densidad de venas en el interior del disco ---

def calcularMapaDensidadVasos(roi_g, mascara_disco, tam_bhat=TAM_BHAT_VASOS,
                              sigma_densidad=SIGMA_DENSIDAD_VASOS,
                              tam_erosion=TAM_EROSION_DISCO_VASOS):
    """
    Detecta las zonas con mayor concentración de vasos sanguíneos en el interior del disco:
      1. Black-Hat morfológico sobre el canal G (máximo contraste de venas oscuras).
      2. Erosión de la máscara del disco para descartar los vasos que ya salen por el borde exterior.
      3. Suavizado Gaussiano local para convertir las venas en un mapa continuo de densidad [0, 255].
    Devuelve (densidad_u8, blackhat_u8, disco_interior).
    """
    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_bhat, tam_bhat))
    blackhat = cv2.morphologyEx(roi_g, cv2.MORPH_BLACKHAT, kernel_bh)

    kernel_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_erosion, tam_erosion))
    disco_interior = cv2.erode(mascara_disco, kernel_er)
    if not np.any(disco_interior):
        disco_interior = mascara_disco.copy()

    mascara_f = disco_interior.astype(np.float32)
    densidad_f = cv2.GaussianBlur(blackhat.astype(np.float32) * mascara_f, (0, 0), sigmaX=sigma_densidad)
    densidad_f *= mascara_f

    en_int = disco_interior > 0
    densidad_u8 = np.zeros_like(roi_g, dtype=np.uint8)
    if np.any(en_int):
        vmin = float(densidad_f[en_int].min())
        vmax = float(densidad_f[en_int].max())
        if vmax - vmin > 1e-3:
            densidad_u8[en_int] = np.clip(
                np.round((densidad_f[en_int] - vmin) / (vmax - vmin) * 255.0),
                0, 255,
            ).astype(np.uint8)

    return densidad_u8, blackhat, disco_interior


def combinarCopaConDensidadVasos(copa_preparada, densidad_vasos, mascara_disco, peso=PESO_DENSIDAD_VASOS):
    """Combina el mapa de palidez de la copa con la densidad de venas interior y reescala a [0, 255]."""
    if peso is None or peso <= 0.0:
        return copa_preparada.copy()

    en_disco = mascara_disco > 0
    combinada = np.zeros_like(copa_preparada, dtype=np.float32)
    combinada[en_disco] = (
        copa_preparada[en_disco].astype(np.float32)
        + float(peso) * densidad_vasos[en_disco].astype(np.float32)
    )

    salida = np.zeros_like(copa_preparada, dtype=np.uint8)
    if np.any(en_disco):
        vmin = float(combinada[en_disco].min())
        vmax = float(combinada[en_disco].max())
        if vmax - vmin > 1e-3:
            salida[en_disco] = np.clip(
                np.round((combinada[en_disco] - vmin) / (vmax - vmin) * 255.0),
                0, 255,
            ).astype(np.uint8)
    return salida


# --- Paso 1: corrección de iluminación, localización y recorte de ROI ---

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


# --- Paso 2: segmentación Otsu en 2 etapas (disco + copa con densidad de venas) ---

def segmentarOtsuDosEtapas(roi_r, roi_g, roi_b, tam_apertura=TAM_APERTURA, tam_cierre=TAM_CIERRE,
                           centro_roi=None, roi_fov=None, canal_copa=CANAL_COPA,
                           tam_cierre_vasos=TAM_CIERRE_VASOS, quitar_rampa_copa=QUITAR_RAMPA_COPA,
                           peso_densidad_vasos=PESO_DENSIDAD_VASOS):
    """Segmenta el disco en R corregido y la copa combinando palidez + densidad vascular interior."""
    kernel_apertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_apertura, tam_apertura))
    kernel_cierre = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_cierre, tam_cierre))
    mascara_valida_r = roi_fov if roi_fov is not None else (roi_r > UMBRAL_FOV)

    # Etapa 1 (Disco)
    umbral_r = calcularUmbralOtsu(roi_r, mascara_valida_r)
    mascara_r = ((roi_r > umbral_r) & mascara_valida_r).astype(np.uint8)
    apertura_r_sin_limpiar = cv2.morphologyEx(mascara_r, cv2.MORPH_OPEN, kernel_apertura)
    apertura_r = limpiarBordes(apertura_r_sin_limpiar, centro_roi=centro_roi)
    cierre_r_sin_filtrar = cv2.morphologyEx(apertura_r, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_r = componentePrincipal(cierre_r_sin_filtrar)

    # Etapa 2 (Copa): preprocesado base + mapa de densidad de venas dentro del disco
    prep = preprocesarCanalCopa(
        roi_g, roi_b, cierre_r,
        canal_copa=canal_copa,
        tam_cierre_vasos=tam_cierre_vasos,
        quitar_rampa=quitar_rampa_copa,
    )
    copa_palidez = prep["copa_preparada"]
    densidad_vasos, blackhat_g, disco_interior = calcularMapaDensidadVasos(roi_g, cierre_r)
    roi_copa_preparada = combinarCopaConDensidadVasos(
        copa_palidez, densidad_vasos, cierre_r, peso=peso_densidad_vasos,
    )

    umbral_g = calcularUmbralOtsu(roi_copa_preparada, cierre_r == 1)
    mascara_g = ((roi_copa_preparada > umbral_g) & (cierre_r == 1)).astype(np.uint8)
    apertura_g_sin_limpiar = cv2.morphologyEx(mascara_g, cv2.MORPH_OPEN, kernel_apertura)
    apertura_g = limpiarBordes(apertura_g_sin_limpiar, centro_roi=centro_roi)
    cierre_g_sin_filtrar = cv2.morphologyEx(apertura_g, cv2.MORPH_CLOSE, kernel_cierre)
    cierre_g = componentePrincipal(cierre_g_sin_filtrar)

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
        "copa_palidez": copa_palidez,
        "blackhat_g": blackhat_g,
        "disco_interior": disco_interior,
        "densidad_vasos": densidad_vasos,
        "roi_copa_preparada": roi_copa_preparada,
        "umbral_g": umbral_g,
        "mascara_g": mascara_g,
        "apertura_g_sin_limpiar": apertura_g_sin_limpiar,
        "apertura_g": apertura_g,
        "cierre_g_sin_filtrar": cierre_g_sin_filtrar,
        "cierre_g": cierre_g,
    }


# --- Paso 3: ajuste de elipses con Transformada de Hough ---

def ajustarHough(cierre_r, cierre_g, usar_mitad_derecha=True, espejo_copa=ESPEJO_COPA,
                 usar_hough_centro_copa=USAR_HOUGH_CENTRO_COPA, sigma_centro_copa=SIGMA_CENTRO_COPA):
    """Extrae contornos binarios y ajusta elipses de Hough."""
    bordes_r = extraerBordesBinarios(cierre_r)
    bordes_g = extraerBordesBinarios(cierre_g)

    bordes_r_mitad, bordes_r_guia, x_corte_r = bordesGuiaMitadLimpia(bordes_r, cierre_r, usar_mitad_derecha)

    if espejo_copa:
        bordes_g_mitad, bordes_g_guia, x_corte_g = bordesGuiaMitadLimpia(bordes_g, cierre_g, usar_mitad_derecha)
    else:
        bordes_g_mitad = bordes_g.copy()
        bordes_g_guia = bordes_g.copy()
        x_corte_g = None

    elipse_disco = houghElipse(bordes_r_guia)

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


def crearFiguraDensidadVasos(loc, otsu):
    """Figura adicional mostrando Black-Hat, densidad vascular interior y mapa combinado de copa."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), num="Densidad de venas y fusión para la copa")
    paneles = [
        (loc["roi_g"] * otsu["cierre_r"], "ROI Canal G (en disco)", "gray"),
        (otsu["blackhat_g"] * otsu["cierre_r"], f"Black-Hat venas (d={TAM_BHAT_VASOS}px)", "inferno"),
        (otsu["densidad_vasos"], f"Densidad venas interior (σ={SIGMA_DENSIDAD_VASOS})", "inferno"),
        (otsu["roi_copa_preparada"], f"Mapa copa (palidez + {PESO_DENSIDAD_VASOS:.2f}·vasos)", "gray"),
    ]
    for ax, (img, titulo, cmap) in zip(axes, paneles):
        ax.imshow(img, cmap=cmap)
        ax.set_title(titulo)
        ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    nombre_img, img_rgb, gt_disco, gt_copa = cargarImagenYgt(
        RUTA_IMAGEN, carpeta_mascaras=CARPETA_MASCARAS, espejo=ESPEJO_HORIZONTAL,
    )

    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)

    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], loc["roi_b"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
        canal_copa=CANAL_COPA,
        tam_cierre_vasos=TAM_CIERRE_VASOS,
        quitar_rampa_copa=QUITAR_RAMPA_COPA,
        peso_densidad_vasos=PESO_DENSIDAD_VASOS,
    )

    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(
        otsu["cierre_r"], otsu["cierre_g"],
        usar_mitad_derecha=usar_mitad_derecha,
        espejo_copa=ESPEJO_COPA,
        usar_hough_centro_copa=USAR_HOUGH_CENTRO_COPA,
        sigma_centro_copa=SIGMA_CENTRO_COPA,
    )

    metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
    metricas_otsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )
    metricas_hough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=TOLERANCIA_FRONTERA_PX,
    )

    imprimirSeccion(f"BORRADOR DENSIDAD DE VENAS — Imagen: {nombre_img} (peso={PESO_DENSIDAD_VASOS})")
    filas = []
    for clave, nombre in [("disco", "Disco"), ("copa", "Copa")]:
        for met, nm in [(metricas_otsu, "Otsu"), (metricas_hough, "Hough")]:
            m = met[clave]
            filas.append([f"{nombre} - {nm}", f"{m['dice']:.3f}", f"{m['precision']:.3f}", f"{m['sensibilidad']:.3f}", f"{m['assd_px']:.1f} px"])
    imprimirTabla(["Estructura / Método", "Dice", "Prec", "Sens", "ASSD"], filas, ["<", ">", ">", ">", ">"])
    c_o, c_h = metricas_otsu["cdr"], metricas_hough["cdr"]
    print(f"  CDR GT: {c_h['cdr_gt']:.3f} | Otsu: {c_o['cdr_pred']:.3f} (|err|={c_o['error_abs_cdr']:.3f}) | Hough: {c_h['cdr_pred']:.3f} (|err|={c_h['error_abs_cdr']:.3f})")

    config_vis = {
        "sigma_gauss": SIGMA_GAUSS,
        "sigma_fondo": SIGMA_FONDO,
        "tam_roi": TAM_ROI,
        "tam_apertura": TAM_APERTURA,
        "tam_cierre": TAM_CIERRE,
        "canal_copa": CANAL_COPA,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "quitar_rampa_copa": QUITAR_RAMPA_COPA,
    }
    figuras = crearFiguras(img_rgb, loc, otsu, hough, metricas_otsu, metricas_hough, config=config_vis)
    figuras["7_densidad_vasos_copa.png"] = crearFiguraDensidadVasos(loc, otsu)

    guardarEjecucion(figuras, parametros={
        "imagen": nombre_img,
        "metodo_tag": ETIQUETA_METODO,
        "peso_densidad_vasos": PESO_DENSIDAD_VASOS,
        "tam_bhat_vasos": TAM_BHAT_VASOS,
        "sigma_densidad_vasos": SIGMA_DENSIDAD_VASOS,
        "tam_erosion_disco_vasos": TAM_EROSION_DISCO_VASOS,
        "tam_cierre_vasos": TAM_CIERRE_VASOS,
        "otsu_copa_dice": redondearSeguro(metricas_otsu["copa"]["dice"], 4),
        "hough_copa_dice": redondearSeguro(metricas_hough["copa"]["dice"], 4),
        "hough_cdr_pred": redondearSeguro(c_h["cdr_pred"], 4),
        "hough_cdr_gt": redondearSeguro(c_h["cdr_gt"], 4),
        "hough_cdr_abs_error": redondearSeguro(c_h["error_abs_cdr"], 4),
    }, carpeta_base=CARPETA_SALIDA)

    plt.show()


if __name__ == "__main__":
    main()
