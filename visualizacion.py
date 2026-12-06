import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from auxiliares import dibujarElipse
from metricas import mapaErrorFrontera


# --- Utilidades de dibujo ---

def finalizarFigura(figura, ejes):
    """Oculta los ejes de todos los paneles y ajusta los márgenes de la figura."""
    for eje in np.ravel(ejes):
        eje.axis("off")
    figura.tight_layout()
    return figura


def combinarMascarasVis(disco, copa):
    """Junta disco (gris=128) y copa (blanco=255) en una sola imagen para comparar con el GT."""
    imagen_vis = np.zeros_like(disco, dtype=np.uint8)
    imagen_vis[disco == 1] = 128
    imagen_vis[copa == 1] = 255
    return imagen_vis


def anadirLeyenda(eje, etiqueta_disco, etiqueta_copa):
    """Añade la leyenda de colores para contornos predichos y contornos de referencia (GT)."""
    elementos = [
        Line2D([0], [0], color=(1, 1, 0), lw=2, label=etiqueta_disco),
        Line2D([0], [0], color=(0, 1, 1), lw=2, label=etiqueta_copa),
        Line2D([0], [0], color=(1, 0, 1), lw=2, label="Ref. Disco"),
        Line2D([0], [0], color=(0, 1, 0), lw=2, label="Ref. Copa"),
    ]
    eje.legend(handles=elementos, loc="upper right", fontsize=9, framealpha=0.85)


def dibujarPanelFrontera(eje, roi_rgb, pred_roi, gt_roi, metricas_est, titulo, error_max=40.0):
    """Dibuja el borde GT en blanco y el borde predicho coloreado según su error en píxeles."""
    mapa_error, _, frontera_gt = mapaErrorFrontera(pred_roi, gt_roi)

    # Oscurecer el fondo RGB para que los contornos destaquen mejor
    eje.imshow((roi_rgb.astype(np.float32) * 0.45).astype(np.uint8))

    filas_gt, cols_gt = np.nonzero(frontera_gt)
    if cols_gt.size > 0:
        eje.scatter(cols_gt, filas_gt, c="white", s=3, linewidths=0, label="Frontera GT")

    filas_pred, cols_pred = np.nonzero(~np.isnan(mapa_error))
    puntos_error = None
    if cols_pred.size > 0:
        puntos_error = eje.scatter(
            cols_pred, filas_pred, c=mapa_error[filas_pred, cols_pred],
            cmap="RdYlGn_r", vmin=0.0, vmax=error_max,
            s=5, linewidths=0, label="Frontera Pred. (error px)",
        )

    tol = metricas_est["tolerancia_px"]
    eje.set_title(
        f"{titulo}\n"
        f"Dice={metricas_est['dice']:.3f} | ASSD={metricas_est['assd_px']:.1f}px | "
        f"HD95={metricas_est['hd95_px']:.1f}px | BF@{tol:.0f}px={metricas_est['bf_score']:.3f}",
        fontsize=10,
    )
    return puntos_error


# --- Figuras del flujo paso a paso ---

def crearFiguraCanalesYRoi(img_rgb, loc, config):
    """Figura 1: canales RGB, estimación y corrección de fondo en R, mapa de localización y ROI."""
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]

    # Marcar el recuadro de la ROI y el centroide detectado sobre la imagen original
    img_con_roi = img_rgb.copy()
    cv2.rectangle(img_con_roi, (x1, y1), (x2, y2), (0, 255, 255), 8)
    cv2.circle(img_con_roi, (cx, cy), 15, (255, 0, 0), -1)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="1. Canales RGB, corrección de iluminación y ROI")
    paneles = [
        (img_rgb, "Original (RGB)", None),
        (loc["r"], "Canal R original", "gray"),
        (loc["g"], "Canal G original", "gray"),
        (loc["b"], "Canal B original", "gray"),
        (loc["fondo_r"], f"Fondo R estimado (Gauss FOV σ={config['sigma_fondo']})", "gray"),
        (loc["r_corr"], "Canal R corregido (R - fondo + 128)", "gray"),
        (loc["suavizado"], f"Mapa localización (G+R)/2 + Gauss σ={config['sigma_gauss']}", "inferno"),
        (img_con_roi, f"ROI recortada ({config['tam_roi']}×{config['tam_roi']})", None),
    ]
    for indice, (eje, (imagen, titulo, mapa_color)) in enumerate(zip(ejes.ravel(), paneles)):
        eje.imshow(imagen, cmap=mapa_color)
        if indice == 6:
            eje.scatter([cx], [cy], c="cyan", s=60, marker="x", linewidths=2)
        eje.set_title(titulo, fontsize=10)

    return finalizarFigura(figura, ejes)


def crearFiguraDiscoOtsu(loc, otsu, config):
    """Figura 2: todas las fases de segmentación del disco (Otsu, apertura, bordes, cierre y comp. principal)."""
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_disco, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comparacion_disco = roi_rgb.copy()
    cv2.drawContours(comparacion_disco, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion_disco, contornos_pred_disco, -1, (255, 255, 0), 3)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="2. Segmentación del Disco (Otsu y morfología)")
    paneles = [
        (loc["roi_r_orig"], "ROI - Canal R original", "gray", None),
        (loc["roi_r"], "ROI - Canal R corregido (Gauss FOV)", "gray", None),
        (otsu["mascara_r"], f"Otsu Canal R corr. (umbral={otsu['umbral_r']:.0f})", "gray", (0, 1)),
        (otsu["apertura_r_sin_limpiar"], f"Apertura ({config['tam_apertura']}px)", "gray", (0, 1)),
        (otsu["apertura_r"], "Tras limpiarBordes (protege centro)", "gray", (0, 1)),
        (otsu["cierre_r_sin_filtrar"], f"Cierre morfológico ({config['tam_cierre']}px)", "gray", (0, 1)),
        (otsu["cierre_r"], "componentePrincipal (Disco final)", "gray", (0, 1)),
        (comparacion_disco, "Disco Otsu (amarillo) vs GT (magenta)", None, None),
    ]
    for eje, (imagen, titulo, mapa_color, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapa_color, **opciones)
        eje.set_title(titulo, fontsize=10)

    return finalizarFigura(figura, ejes)


def crearFiguraCopaOtsu(loc, otsu, config):
    """Figura 3: preprocesado anti-sesgo de la copa (sin venas y plano ajustado) y segmentación Otsu."""
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_disco, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_copa, _ = cv2.findContours(otsu["cierre_g"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comparacion_otsu = roi_rgb.copy()
    cv2.drawContours(comparacion_otsu, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion_otsu, contornos_gt_copa, -1, (0, 255, 0), 3)
    cv2.drawContours(comparacion_otsu, contornos_pred_disco, -1, (255, 255, 0), 3)
    cv2.drawContours(comparacion_otsu, contornos_pred_copa, -1, (0, 255, 255), 3)

    # Configurar el mapa de color del plano ajustado dejando negro el exterior del disco (valores NaN)
    plano = otsu["plano_en_disco"]
    mapa_rampa = plt.cm.inferno.copy()
    mapa_rampa.set_bad(color="black")

    pendiente_x, _, _ = otsu["coefs_rampa"]
    tiene_plano = np.any(~np.isnan(plano))
    if tiene_plano:
        valor_min, valor_max = float(np.nanmin(plano)), float(np.nanmax(plano))
        titulo_plano = f"Plano ajustado en disco ({valor_min:.0f}→{valor_max:.0f} | dx={pendiente_x:+.2f}/px)"
    else:
        titulo_plano = "Plano ajustado en disco"

    canal = config["canal_copa"]
    tam_vasos = config["tam_cierre_vasos"]
    titulo_vasos = (
        f"Cierre en grises (sin venas, {tam_vasos}px)"
        if tam_vasos and tam_vasos > 0
        else "Sin cierre en grises (desactivado)"
    )
    titulo_prep = (
        "Sin venas y sin rampa (entrada Otsu)"
        if config["quitar_rampa_copa"]
        else "Sin restar rampa (entrada Otsu)"
    )

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="3. Preprocesado anti-sesgo y segmentación de la Copa")

    # Fila 1: preprocesado de la copa paso a paso
    ejes[0, 0].imshow(otsu["canal_copa_base_disco"], cmap="gray")
    ejes[0, 0].set_title(f"Canal base {canal} dentro del disco", fontsize=10)

    ejes[0, 1].imshow(otsu["canal_copa_sin_vasos_disco"], cmap="gray")
    ejes[0, 1].set_title(titulo_vasos, fontsize=10)

    imagen_plano = ejes[0, 2].imshow(plano, cmap=mapa_rampa)
    ejes[0, 2].set_title(titulo_plano, fontsize=10)
    if tiene_plano:
        barra = figura.colorbar(imagen_plano, ax=ejes[0, 2], fraction=0.046, pad=0.03)
        barra.ax.tick_params(labelsize=8)

    ejes[0, 3].imshow(otsu["roi_copa_preparada"], cmap="gray")
    ejes[0, 3].set_title(titulo_prep, fontsize=10)

    # Fila 2: umbralización Otsu, limpieza morfológica y comparación contra GT
    ejes[1, 0].imshow(otsu["mascara_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 0].set_title(f"Otsu Copa (umbral={otsu['umbral_g']:.0f})", fontsize=10)

    ejes[1, 1].imshow(otsu["apertura_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 1].set_title(f"Apertura ({config['tam_apertura']}px) + limpiarBordes", fontsize=10)

    ejes[1, 2].imshow(otsu["cierre_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 2].set_title(f"Cierre ({config['tam_cierre']}px) + comp. principal", fontsize=10)

    ejes[1, 3].imshow(comparacion_otsu)
    ejes[1, 3].set_title("Comparación Otsu (Disco + Copa) vs GT", fontsize=10)
    anadirLeyenda(ejes[1, 3], "Pred. Disco (Otsu R)", f"Pred. Copa (Otsu {canal})")

    return finalizarFigura(figura, ejes)


def crearFiguraBordesYHough(hough):
    """Figura 4: contornos completos, guía (con o sin espejo), elipses de Hough y máscaras finales."""
    lado = hough["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="

    # Preparar paneles visuales del disco (con línea roja en el eje de corte x_corte_r)
    vis_bordes_disco = cv2.cvtColor(hough["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    vis_mitad_disco = cv2.cvtColor(hough["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(vis_mitad_disco, (hough["x_corte_r"], 0), (hough["x_corte_r"], vis_mitad_disco.shape[0] - 1), (255, 0, 0), 2)
    vis_guia_disco = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(vis_guia_disco, hough["elipse_disco"], (255, 255, 0), grosor=3)

    # Preparar paneles visuales de la copa (contorno completo o mitad reflejada según configuración)
    vis_bordes_copa = cv2.cvtColor(hough["bordes_g"] * 255, cv2.COLOR_GRAY2RGB)
    vis_mitad_copa = cv2.cvtColor(hough["bordes_g_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    if hough["espejo_copa"] and hough["x_corte_g"] is not None:
        cv2.line(vis_mitad_copa, (hough["x_corte_g"], 0), (hough["x_corte_g"], vis_mitad_copa.shape[0] - 1), (255, 0, 0), 2)
        titulo_mitad_copa = f"Mitad {lado} Copa (x {condicion} {hough['x_corte_g']})"
        titulo_guia_copa = "Guía simétrica + Hough Elipse (Copa)"
    else:
        titulo_mitad_copa = "Borde usado en Copa (sin espejo)"
        titulo_guia_copa = "Contorno completo + Hough Elipse (Copa)"

    vis_guia_copa = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(vis_guia_copa, hough["elipse_copa"], (0, 255, 255), grosor=3)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="4. Bordes binarios y ajuste de elipses (Hough)")
    paneles = [
        (vis_bordes_disco, "Borde binario completo Disco", None, None),
        (vis_mitad_disco, f"Mitad {lado} Disco (x {condicion} {hough['x_corte_r']})", None, None),
        (vis_guia_disco, "Guía simétrica + Hough Elipse (Disco)", None, None),
        (hough["mascara_elip_r"], "Máscara Elipse Hough (Disco)", "gray", (0, 1)),
        (vis_bordes_copa, "Borde binario completo Copa", None, None),
        (vis_mitad_copa, titulo_mitad_copa, None, None),
        (vis_guia_copa, titulo_guia_copa, None, None),
        (hough["mascara_elip_g"], "Máscara Elipse Hough (Copa)", "gray", (0, 1)),
    ]
    for eje, (imagen, titulo, mapa_color, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapa_color, **opciones)
        eje.set_title(titulo, fontsize=10)

    return finalizarFigura(figura, ejes)


def crearFiguraHoughVsGt(loc, hough):
    """Figura 5: comparación visual de las máscaras y elipses finales de Hough frente al GT."""
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mascara_gt_vis = combinarMascarasVis(loc["roi_gt_disco"], loc["roi_gt_copa"])
    mascara_elip_vis = combinarMascarasVis(hough["mascara_elip_r"], hough["mascara_elip_g"])

    comparacion_elipses = roi_rgb.copy()
    cv2.drawContours(comparacion_elipses, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion_elipses, contornos_gt_copa, -1, (0, 255, 0), 3)
    dibujarElipse(comparacion_elipses, hough["elipse_disco"], (255, 255, 0), grosor=3)
    dibujarElipse(comparacion_elipses, hough["elipse_copa"], (0, 255, 255), grosor=3)

    figura, ejes = plt.subplots(1, 3, figsize=(18, 6), num="5. Hough Elipses vs Ground Truth (ROI)")
    ejes[0].imshow(mascara_gt_vis, cmap="gray", vmin=0, vmax=255)
    ejes[0].set_title("Ground Truth (Disco gris, Copa blanca)")
    ejes[1].imshow(mascara_elip_vis, cmap="gray", vmin=0, vmax=255)
    ejes[1].set_title("Hough Elipses (Disco gris, Copa blanca)")
    ejes[2].imshow(comparacion_elipses)
    ejes[2].set_title("Comparación de bordes: Hough Elipses vs GT")
    anadirLeyenda(ejes[2], "Hough Elipse Disco", "Hough Elipse Copa")

    return finalizarFigura(figura, ejes)


def crearFiguraValidacionFronteras(loc, otsu, hough, metricas_otsu, metricas_hough):
    """Figura 6: mapas de error en píxeles sobre la frontera predicha (Otsu vs Hough, disco y copa)."""
    if metricas_otsu is None or metricas_hough is None:
        return None

    roi_rgb = loc["roi_rgb"]
    figura, ejes = plt.subplots(2, 2, figsize=(14, 12), num="6. Validación de fronteras (Error en píxeles)")
    paneles = [
        (ejes[0, 0], otsu["cierre_r"], loc["roi_gt_disco"], metricas_otsu["disco"], "Disco — Otsu (Cierre)"),
        (ejes[0, 1], hough["mascara_elip_r"], loc["roi_gt_disco"], metricas_hough["disco"], "Disco — Hough Elipses"),
        (ejes[1, 0], otsu["cierre_g"], loc["roi_gt_copa"], metricas_otsu["copa"], "Copa — Otsu (Cierre)"),
        (ejes[1, 1], hough["mascara_elip_g"], loc["roi_gt_copa"], metricas_hough["copa"], "Copa — Hough Elipses"),
    ]
    mapa_color_ref = None
    for eje, pred_roi, gt_roi, metrica, titulo in paneles:
        puntos = dibujarPanelFrontera(eje, roi_rgb, pred_roi, gt_roi, metrica, titulo, error_max=40.0)
        if puntos is not None:
            mapa_color_ref = puntos
        eje.axis("off")

    # Dejar un margen a la derecha para la barra de color compartida
    figura.tight_layout(rect=[0, 0, 0.92, 1])
    if mapa_color_ref is not None:
        eje_barra = figura.add_axes([0.93, 0.15, 0.02, 0.7])
        barra_color = figura.colorbar(mapa_color_ref, cax=eje_barra)
        barra_color.set_label("Distancia a frontera GT (píxeles)")

    return figura


# --- Utilidades de impresión por terminal ---

def imprimirSeccion(titulo, ancho=100):
    """Imprime un encabezado de sección bien diferenciado con líneas de '='."""
    print("\n" + "=" * ancho)
    print(f"  {titulo}")
    print("=" * ancho)


def imprimirTabla(cabeceras, filas, alineaciones=None):
    """Imprime una tabla alineada con bordes claros; usar None en filas inserta un separador."""
    if alineaciones is None:
        alineaciones = ["<"] * len(cabeceras)

    # Calcular el ancho necesario para cada columna según cabeceras y valores
    anchos = [len(str(c)) for c in cabeceras]
    for fila in filas:
        if fila is None:
            continue
        for i, valor in enumerate(fila):
            anchos[i] = max(anchos[i], len(str(valor)))

    borde_fino = "+" + "+".join("-" * (w + 2) for w in anchos) + "+"
    borde_cabecera = "+" + "+".join("=" * (w + 2) for w in anchos) + "+"

    def formatearFila(celdas):
        partes = [f" {str(v):{a}{w}} " for v, a, w in zip(celdas, alineaciones, anchos)]
        return "|" + "|".join(partes) + "|"

    print(borde_fino)
    print(formatearFila(cabeceras))
    print(borde_cabecera)
    for fila in filas:
        if fila is None:
            print(borde_fino)
        else:
            print(formatearFila(fila))
    print(borde_fino)


def imprimirGuiaMetricas(tolerancia_px=5.0):
    """Imprime una guía breve de todas las métricas: qué miden, para qué se usan y qué datos usan."""
    imprimirSeccion("GUÍA DE MÉTRICAS UTILIZADAS")
    guia = [
        ("Error centroide",
         "Distancia (px) entre el centro detectado y el centro real del disco.",
         "Comprobar si el Paso 1 apunta al disco o se desvía a un reflejo.",
         "Centroide detectado (cx, cy) y centroide del disco GT."),
        ("Cobertura ROI",
         "Porcentaje del área del disco GT contenido dentro del recorte ROI.",
         "Verificar que la ROI (600x600) no corta ningún trozo del disco.",
         "Caja de la ROI y máscara binaria del disco GT."),
        ("Dice",
         "Solapamiento global entre máscara predicha y GT (de 0 a 1; 1 = perfecto).",
         "Métrica principal de calidad de segmentación (estándar en REFUGE).",
         "Píxeles de aciertos (TP), falsos positivos (FP) y falsos negativos (FN)."),
        ("IoU (Jaccard)",
         "Intersección dividida entre unión de ambas máscaras (de 0 a 1).",
         "Medir solapamiento de área penalizando más los errores que Dice.",
         "Píxeles TP, FP y FN de las máscaras predicha y GT."),
        ("Precisión",
         "Fracción de píxeles predichos que son realmente correctos (de 0 a 1).",
         "Detectar sobresegmentación (si es baja, la máscara se pasa hacia fuera).",
         "Píxeles TP y FP de las máscaras predicha y GT."),
        ("Sensibilidad",
         "Fracción de la estructura real (GT) cubierta por la predicción (0 a 1).",
         "Detectar subsegmentación (si es baja, la máscara se queda corta).",
         "Píxeles TP y FN de las máscaras predicha y GT."),
        ("ASSD (px)",
         "Distancia media (px) entre el contorno predicho y el contorno GT.",
         "Medir el error geométrico típico del borde en píxeles.",
         "Contornos de 1 px (predicho y GT) y transformada de distancia euclídea."),
        ("HD95 / HD (px)",
         "Error máximo del borde (HD) o percentil 95 ignorando picos extremos (HD95).",
         "Detectar salientes o deformaciones locales graves en el contorno.",
         "Distancias euclídeas entre todos los píxeles de los contornos predicho y GT."),
        (f"BF@{tolerancia_px:.0f}px",
         f"F1-score de los píxeles de borde a distancia <= {tolerancia_px:.0f} px del contorno GT.",
         "Medir qué fracción del contorno queda prácticamente clavada al GT.",
         "Contornos de 1 px (predicho y GT) y umbral de tolerancia en píxeles."),
        ("CDR / Error / MAE",
         "Cociente altura_copa / altura_disco, su diferencia con el GT y error absoluto.",
         "Indicador clínico de glaucoma; el signo indica sesgo y |err|/MAE la magnitud.",
         "Altura vertical (px) de las máscaras de copa y disco (predichas y GT)."),
    ]
    for nombre, mide, uso, datos in guia:
        print(f"  * {nombre}:")
        print(f"      - Qué mide : {mide}")
        print(f"      - Uso      : {uso}")
        print(f"      - Datos    : {datos}")


# --- Orquestador de figuras ---

def crearFiguras(img_rgb, loc, otsu, hough, metricas_otsu=None, metricas_hough=None, config=None):
    """Construye las 6 figuras completas del flujo para mostrar por pantalla y guardar en disco."""
    config = config or {}
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(img_rgb, loc, config),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsu, config),
        "3_preprocesado_y_segmentacion_copa.png": crearFiguraCopaOtsu(loc, otsu, config),
        "4_bordes_y_hough.png": crearFiguraBordesYHough(hough),
        "5_hough_vs_gt.png": crearFiguraHoughVsGt(loc, hough),
        "6_validacion_fronteras.png": crearFiguraValidacionFronteras(loc, otsu, hough, metricas_otsu, metricas_hough),
    }
