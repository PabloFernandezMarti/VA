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
        (loc["suavizado"], f"Mapa DoG (G+R)/2 (σ={config['sigma_gauss']}−{config['sigma_fondo']}, sin mesetas)", "inferno"),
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

    # Fila 2: umbralización Otsu, limpieza morfológica (con Convex Hull si está activo) y comparación contra GT
    ejes[1, 0].imshow(otsu["mascara_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 0].set_title(f"Otsu Copa (umbral={otsu['umbral_g']:.0f})", fontsize=10)

    ejes[1, 1].imshow(otsu["apertura_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 1].set_title(f"Apertura ({config['tam_apertura']}px) + limpiarBordes", fontsize=10)

    ejes[1, 2].imshow(otsu["cierre_g"], cmap="gray", vmin=0, vmax=1)
    if config.get("usar_convex_hull_copa", False):
        titulo_final_copa = "Envolvente convexa (Convex Hull)"
    else:
        titulo_final_copa = f"Cierre ({config['tam_cierre']}px) + comp. principal"
    ejes[1, 2].set_title(titulo_final_copa, fontsize=10)

    ejes[1, 3].imshow(comparacion_otsu)
    ejes[1, 3].set_title("Comparación Otsu (Disco + Copa) vs GT", fontsize=10)
    etiqueta_copa_leyenda = f"Pred. Copa (Convex Hull {canal})" if config.get("usar_convex_hull_copa", False) else f"Pred. Copa (Otsu {canal})"
    anadirLeyenda(ejes[1, 3], "Pred. Disco (Otsu R)", etiqueta_copa_leyenda)

    return finalizarFigura(figura, ejes)


def crearFiguraBordesYHough(hough, otsu=None):
    """Figura 4 (V1): máscara inicial Otsu, contorno, mitad limpia, efecto espejo, Hough y máscara final."""
    lado = hough["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="

    # Preparar paneles visuales del disco (con línea roja en el eje de corte x_corte_r)
    vis_bordes_disco = cv2.cvtColor(hough["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    vis_mitad_disco = cv2.cvtColor(hough["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(vis_mitad_disco, (hough["x_corte_r"], 0), (hough["x_corte_r"], vis_mitad_disco.shape[0] - 1), (255, 0, 0), 2)
    vis_espejo_disco = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(vis_espejo_disco, (hough["x_corte_r"], 0), (hough["x_corte_r"], vis_espejo_disco.shape[0] - 1), (255, 0, 0), 1)
    vis_hough_disco = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(vis_hough_disco, hough["elipse_disco"], (255, 255, 0), grosor=3)

    # Preparar paneles visuales de la copa (contorno completo o mitad reflejada según configuración)
    vis_bordes_copa = cv2.cvtColor(hough["bordes_g"] * 255, cv2.COLOR_GRAY2RGB)
    vis_mitad_copa = cv2.cvtColor(hough["bordes_g_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    vis_espejo_copa = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    if hough["espejo_copa"] and hough["x_corte_g"] is not None:
        cv2.line(vis_mitad_copa, (hough["x_corte_g"], 0), (hough["x_corte_g"], vis_mitad_copa.shape[0] - 1), (255, 0, 0), 2)
        cv2.line(vis_espejo_copa, (hough["x_corte_g"], 0), (hough["x_corte_g"], vis_espejo_copa.shape[0] - 1), (255, 0, 0), 1)
        titulo_mitad_copa = f"Mitad {lado} Copa (x {condicion} {hough['x_corte_g']})"
        titulo_espejo_copa = "Efecto espejo Copa (guía)"
        titulo_hough_copa = "Hough Elipse sobre guía (Copa)"
    else:
        titulo_mitad_copa = "Borde usado en Copa (sin espejo)"
        titulo_espejo_copa = "Contorno guía Copa (sin espejo)"
        titulo_hough_copa = "Contorno + Hough Elipse (Copa)"

    vis_hough_copa = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(vis_hough_copa, hough["elipse_copa"], (0, 255, 255), grosor=3)

    if otsu is not None:
        figura, ejes = plt.subplots(2, 6, figsize=(23, 8.2), num="4. Máscara inicial, efecto espejo y ajuste Hough")
        paneles = [
            (otsu["cierre_r"], "1. Máscara inicial Disco (Otsu)", "gray", (0, 1)),
            (vis_bordes_disco, "2. Borde completo Disco", None, None),
            (vis_mitad_disco, f"3. Mitad {lado} (x {condicion} {hough['x_corte_r']})", None, None),
            (vis_espejo_disco, "4. Efecto espejo (guía simétrica)", None, None),
            (vis_hough_disco, "5. Ajuste Hough (Disco)", None, None),
            (hough["mascara_elip_r"], "6. Máscara final Hough (Disco)", "gray", (0, 1)),
            (otsu["cierre_g"], "1. Máscara inicial Copa", "gray", (0, 1)),
            (vis_bordes_copa, "2. Borde completo Copa", None, None),
            (vis_mitad_copa, f"3. {titulo_mitad_copa}", None, None),
            (vis_espejo_copa, f"4. {titulo_espejo_copa}", None, None),
            (vis_hough_copa, f"5. {titulo_hough_copa}", None, None),
            (hough["mascara_elip_g"], "6. Máscara final Hough (Copa)", "gray", (0, 1)),
        ]
    else:
        figura, ejes = plt.subplots(2, 5, figsize=(21, 8.5), num="4. Bordes, efecto espejo y ajuste de elipses (Hough)")
        paneles = [
            (vis_bordes_disco, "Borde binario completo Disco", None, None),
            (vis_mitad_disco, f"Mitad {lado} Disco (x {condicion} {hough['x_corte_r']})", None, None),
            (vis_espejo_disco, "Efecto espejo Disco (guía simétrica)", None, None),
            (vis_hough_disco, "Guía simétrica + Hough Elipse (Disco)", None, None),
            (hough["mascara_elip_r"], "Máscara Elipse Hough (Disco)", "gray", (0, 1)),
            (vis_bordes_copa, "Borde binario completo Copa", None, None),
            (vis_mitad_copa, titulo_mitad_copa, None, None),
            (vis_espejo_copa, titulo_espejo_copa, None, None),
            (vis_hough_copa, titulo_hough_copa, None, None),
            (hough["mascara_elip_g"], "Máscara Elipse Hough (Copa)", "gray", (0, 1)),
        ]

    for eje, (imagen, titulo, mapa_color, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapa_color, **opciones)
        eje.set_title(titulo, fontsize=9.5)

    return finalizarFigura(figura, ejes)


def crearFiguraHoughDiscoV2(otsu_disco, hough_disco):
    """Figura 3 (V2): transición de máscara inicial del disco -> borde -> mitad limpia -> espejo -> Hough -> máscara final."""
    lado = hough_disco["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="
    x_corte = hough_disco["x_corte_r"]

    vis_bordes = cv2.cvtColor(hough_disco["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    vis_mitad = cv2.cvtColor(hough_disco["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(vis_mitad, (x_corte, 0), (x_corte, vis_mitad.shape[0] - 1), (255, 0, 0), 2)

    vis_espejo = cv2.cvtColor(hough_disco["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(vis_espejo, (x_corte, 0), (x_corte, vis_espejo.shape[0] - 1), (255, 0, 0), 1)

    vis_hough = cv2.cvtColor(hough_disco["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(vis_hough, hough_disco["elipse_disco"], (255, 255, 0), grosor=3)

    figura, ejes = plt.subplots(2, 3, figsize=(16.5, 10), num="3. Disco: máscara inicial, efecto espejo y ajuste Hough")
    paneles = [
        (otsu_disco["cierre_r"], "1. Máscara inicial del disco (Otsu + cierre)", "gray", (0, 1)),
        (vis_bordes, "2. Contorno binario completo (1 px)", None, None),
        (vis_mitad, f"3. Mitad limpia {lado} (x {condicion} {x_corte})", None, None),
        (vis_espejo, "4. Efecto espejo (guía simétrica reflejada)", None, None),
        (vis_hough, "5. Ajuste de elipse por Hough sobre guía", None, None),
        (hough_disco["mascara_elip_r"], "6. Máscara final del disco (Elipse Hough)", "gray", (0, 1)),
    ]
    for eje, (imagen, titulo, mapa_color, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapa_color, **opciones)
        eje.set_title(titulo, fontsize=10.5)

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


# --- Visualización específica de Variante 2 (Perfiles radiales RGB) ---

def crearFiguraPerfilesRadialesCopa(loc, hough_disco, copa_radial, config):
    """Figura 3 (V2): radios sobre el disco y gráficas de intensidad RGB/GB a lo largo del radio."""
    roi_rgb = loc["roi_rgb"]
    perfiles = copa_radial["perfiles"]
    elipse_disco = hough_disco["elipse_disco"]
    elipse_copa = copa_radial["elipse_copa"]
    ratio_med = copa_radial["ratio_mediana"]

    figura, ejes = plt.subplots(2, 2, figsize=(16, 11), num="4. Detección de Copa por Perfiles Radiales RGB (V2)")

    # Panel 1: ROI con los radios trazados en la mitad limpia, puntos detectados y elipses
    eje_img = ejes[0, 0]
    img_radios = roi_rgb.copy()
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img_radios, contornos_gt_copa, -1, (0, 255, 0), 2)
    dibujarElipse(img_radios, elipse_disco, (255, 255, 0), grosor=2)
    dibujarElipse(img_radios, elipse_copa, (0, 255, 255), grosor=3)
    eje_img.imshow(img_radios)

    if elipse_disco is not None:
        xc, yc = elipse_disco[0], elipse_disco[1]
        for perfil in perfiles:
            eje_img.plot([xc, perfil["x_fin"]], [yc, perfil["y_fin"]], color="white", lw=1.0, alpha=0.65)
            eje_img.scatter([perfil["x_copa"]], [perfil["y_copa"]], c="cyan", s=28, edgecolors="black", linewidths=0.5, zorder=5)
        eje_img.scatter([xc], [yc], c="yellow", s=90, marker="*", edgecolors="black", zorder=6)

    eje_img.set_title(
        f"Radios en mitad {copa_radial['lado_radios']} ({len(perfiles)} radios) | "
        f"Ratio copa/disco = {ratio_med:.3f}",
        fontsize=10,
    )
    anadirLeyenda(eje_img, "Elipse Disco", "Copa Radial RGB")
    eje_img.axis("off")

    if not perfiles:
        for eje in (ejes[0, 1], ejes[1, 0], ejes[1, 1]):
            eje.axis("off")
        figura.tight_layout()
        return figura

    r_norm = perfiles[0]["r_norm"]

    # Panel 2: Perfil mediano de R, G y B sin venas a lo largo del radio normalizado
    eje_rgb = ejes[0, 1]
    med_r = np.median([p["R_limpio"] for p in perfiles], axis=0)
    med_g = np.median([p["G_limpio"] for p in perfiles], axis=0)
    med_b = np.median([p["B_limpio"] for p in perfiles], axis=0)

    eje_rgb.axvspan(0.78, 0.92, color="orange", alpha=0.18, label="Zona estable del rim (0.78–0.92)")
    eje_rgb.plot(r_norm, med_r, color="red", lw=2.2, label="Canal R (sin venas)")
    eje_rgb.plot(r_norm, med_g, color="green", lw=2.2, label="Canal G (sin venas)")
    eje_rgb.plot(r_norm, med_b, color="blue", lw=2.2, label="Canal B (sin venas)")
    eje_rgb.axvline(ratio_med, color="darkcyan", ls="--", lw=2.0, label=f"Borde copa detectado ({ratio_med:.2f})")
    eje_rgb.set_title("Patrón radial RGB mediano (centro del disco = 0 → borde = 1)", fontsize=10)
    eje_rgb.set_xlabel("Radio normalizado (r / R_disco)")
    eje_rgb.set_ylabel("Intensidad (0–255)")
    eje_rgb.set_xlim(0.0, 1.0)
    eje_rgb.grid(True, alpha=0.3)
    eje_rgb.legend(loc="lower left", fontsize=8)

    # Panel 3: Curvas (G+B)/2 de todos los radios individuales y su mediana
    eje_gb = ejes[1, 0]
    med_gb = np.median([p["GB_limpio"] for p in perfiles], axis=0)
    eje_gb.axvspan(0.78, 0.92, color="orange", alpha=0.18, label="Zona estable del rim")
    for perfil in perfiles:
        eje_gb.plot(r_norm, perfil["GB_limpio"], color="steelblue", lw=1.0, alpha=0.45)
        eje_gb.scatter([perfil["radio_rel"]], [perfil["umbral"]], color="darkcyan", s=18, alpha=0.7)
    eje_gb.plot(r_norm, med_gb, color="navy", lw=2.5, label="Mediana (G+B)/2")
    eje_gb.axvline(ratio_med, color="darkcyan", ls="--", lw=2.0, label=f"Mediana corte ({ratio_med:.2f})")
    eje_gb.set_title("Perfiles individuales (G+B)/2 y corte desde el rim hacia el centro", fontsize=10)
    eje_gb.set_xlabel("Radio normalizado (r / R_disco)")
    eje_gb.set_ylabel("Intensidad (G + B) / 2")
    eje_gb.set_xlim(0.0, 1.0)
    eje_gb.grid(True, alpha=0.3)
    eje_gb.legend(loc="lower left", fontsize=8)

    # Panel 4: Ejemplo de efecto del cierre 1D sobre el radio más afectado por venas
    eje_venas = ejes[1, 1]
    mas_venas = max(perfiles, key=lambda p: float(np.max(p["G_limpio"] - p["G"])))
    gb_crudo = 0.5 * (mas_venas["G"] + mas_venas["B"])
    eje_venas.plot(r_norm, gb_crudo, color="gray", lw=1.5, ls=":", label="Perfil (G+B)/2 original (con venas)")
    eje_venas.plot(r_norm, mas_venas["GB_limpio"], color="teal", lw=2.2, label=f"Tras cierre 1D ({config.get('tam_cierre_1d', 11)} muestras)")
    eje_venas.axhline(mas_venas["nivel_rim"], color="orange", ls="--", lw=1.3, label=f"Nivel estable rim ({mas_venas['nivel_rim']:.0f})")
    eje_venas.axhline(mas_venas["umbral"], color="crimson", ls="-.", lw=1.3, label=f"Umbral corte ({mas_venas['umbral']:.0f})")
    eje_venas.axvline(mas_venas["radio_rel"], color="darkcyan", ls="--", lw=1.8, label=f"Corte en este radio ({mas_venas['radio_rel']:.2f})")
    eje_venas.set_title(f"Efecto del cierre 1D y umbral (radio a {mas_venas['angulo_deg']:.0f}°)", fontsize=10)
    eje_venas.set_xlabel("Radio normalizado (r / R_disco)")
    eje_venas.set_ylabel("Intensidad (G + B) / 2")
    eje_venas.set_xlim(0.0, 1.0)
    eje_venas.grid(True, alpha=0.3)
    eje_venas.legend(loc="lower left", fontsize=8)

    figura.tight_layout()
    return figura


def crearFiguraValidacionFronterasV2(loc, otsu_disco, hough_disco, copa_radial, metricas_otsu_disco, metricas_final):
    """Figura 5 (V2): error de frontera en píxeles para Disco (Otsu y Hough) y Copa (Radial RGB)."""
    if metricas_final is None:
        return None

    roi_rgb = loc["roi_rgb"]
    figura, ejes = plt.subplots(1, 3, figsize=(19, 6), num="6. Validación de fronteras (V2 - Error en píxeles)")
    paneles = [
        (ejes[0], otsu_disco["cierre_r"], loc["roi_gt_disco"], metricas_otsu_disco["disco"], "Disco — Otsu (Cierre)"),
        (ejes[1], hough_disco["mascara_elip_r"], loc["roi_gt_disco"], metricas_final["disco"], "Disco — Hough Elipses"),
        (ejes[2], copa_radial["mascara_copa"], loc["roi_gt_copa"], metricas_final["copa"], "Copa — Perfiles Radiales RGB"),
    ]
    mapa_color_ref = None
    for eje, pred_roi, gt_roi, metrica, titulo in paneles:
        puntos = dibujarPanelFrontera(eje, roi_rgb, pred_roi, gt_roi, metrica, titulo, error_max=40.0)
        if puntos is not None:
            mapa_color_ref = puntos
        eje.axis("off")

    figura.tight_layout(rect=[0, 0, 0.93, 1])
    if mapa_color_ref is not None:
        eje_barra = figura.add_axes([0.94, 0.15, 0.015, 0.7])
        barra_color = figura.colorbar(mapa_color_ref, cax=eje_barra)
        barra_color.set_label("Distancia a frontera GT (píxeles)")

    return figura


def crearFigurasV2(img_rgb, loc, otsu_disco, hough_disco, copa_radial, metricas_otsu_disco=None, metricas_final=None, config=None):
    """Construye las 6 figuras del flujo de la Variante 2 (incluyendo espejo + Hough del disco)."""
    config = config or {}
    hough_comb = {
        "elipse_disco": hough_disco["elipse_disco"],
        "elipse_copa": copa_radial["elipse_copa"],
        "mascara_elip_r": hough_disco["mascara_elip_r"],
        "mascara_elip_g": copa_radial["mascara_copa"],
    }
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(img_rgb, loc, config),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsu_disco, config),
        "3_espejo_y_hough_disco.png": crearFiguraHoughDiscoV2(otsu_disco, hough_disco),
        "4_perfiles_radiales_rgb_copa.png": crearFiguraPerfilesRadialesCopa(loc, hough_disco, copa_radial, config),
        "5_resultado_vs_gt.png": crearFiguraHoughVsGt(loc, hough_comb),
        "6_validacion_fronteras.png": crearFiguraValidacionFronterasV2(
            loc, otsu_disco, hough_disco, copa_radial, metricas_otsu_disco, metricas_final,
        ),
    }


def crearFiguraCurvaRoc(curvas_por_lote, titulo="Curva ROC — Detección de Glaucoma por CDR"):
    """Genera la figura de curva ROC con ROC-AUC y punto operativo (umbral Youden) por lote."""
    figura, eje = plt.subplots(figsize=(8.2, 6.5), num=titulo)
    eje.plot([0.0, 1.0], [0.0, 1.0], color="gray", ls="--", lw=1.4, label="Azar (ROC-AUC = 0.500)")

    paleta = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, item in enumerate(curvas_por_lote):
        color = paleta[idx % len(paleta)]
        roc = item["roc"]
        clas = item["clasificacion"]
        nombre = item["nombre"]
        etiqueta = f"{nombre} (ROC-AUC = {roc['auc']:.3f})"
        eje.plot(roc["fpr"], roc["tpr"], color=color, lw=2.4, label=etiqueta)

        # Marcar el punto operativo correspondiente al umbral de CDR seleccionado
        if clas is not None and not np.isnan(clas["sensibilidad"]) and not np.isnan(clas["especificidad"]):
            fpr_op = 1.0 - clas["especificidad"]
            tpr_op = clas["sensibilidad"]
            eje.scatter(
                [fpr_op], [tpr_op],
                color=color, s=85, zorder=6, edgecolors="black", linewidths=1.1,
                label=(
                    f"  Punto {nombre} (CDR ≥ {clas['umbral_cdr']:.3f}: "
                    f"Sens={100 * tpr_op:.1f}%, Esp={100 * clas['especificidad']:.1f}%)"
                ),
            )

    eje.set_xlim(-0.02, 1.02)
    eje.set_ylim(-0.02, 1.04)
    eje.set_xlabel("Tasa de Falsos Positivos (FPR = 1 − Especificidad)", fontsize=10.5)
    eje.set_ylabel("Tasa de Verdaderos Positivos (TPR = Sensibilidad)", fontsize=10.5)
    eje.set_title(titulo, fontsize=12, fontweight="bold")
    eje.grid(True, linestyle=":", alpha=0.55)
    eje.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.92)
    figura.tight_layout()
    return figura


def crearFiguraMatrizConfusion(lotes_clasificacion, titulo="Matriz de Confusión — Detección de Glaucoma"):
    """Genera una gráfica de matriz de confusión (VP, VN, FP, FN con conteos y %) para uno o varios lotes."""
    n_lotes = len(lotes_clasificacion)
    ancho = 6.2 * n_lotes + 0.8
    figura, ejes = plt.subplots(1, n_lotes, figsize=(ancho, 5.6), num=titulo)
    if n_lotes == 1:
        ejes = [ejes]

    for eje, item in zip(ejes, lotes_clasificacion):
        c = item["clasificacion"]
        roc = item.get("roc")
        nombre = item["nombre"]

        # Filas = clase real [Ojo sano, Glaucoma]; Columnas = predicción [Ojo sano, Glaucoma]
        matriz_pct = np.array([
            [c["pct_vn_clase"], c["pct_fp_clase"]],
            [c["pct_fn_clase"], c["pct_vp_clase"]],
        ], dtype=np.float64)
        etiquetas_celda = [
            [
                ("VN", c["vn"], c["pct_vn_clase"], c["pct_vn_total"]),
                ("FP", c["fp"], c["pct_fp_clase"], c["pct_fp_total"]),
            ],
            [
                ("FN", c["fn"], c["pct_fn_clase"], c["pct_fn_total"]),
                ("VP", c["vp"], c["pct_vp_clase"], c["pct_vp_total"]),
            ],
        ]

        eje.imshow(matriz_pct, cmap="Blues", vmin=0.0, vmax=100.0)
        for fila in range(2):
            for col in range(2):
                sigla, conteo, pct_clase, pct_total = etiquetas_celda[fila][col]
                color_txt = "white" if matriz_pct[fila, col] >= 55.0 else "#1a1a1a"
                texto = (
                    f"{sigla}: {conteo}\n"
                    f"({pct_clase:.1f}% clase)\n"
                    f"[{pct_total:.1f}% total]"
                )
                eje.text(
                    col, fila, texto, ha="center", va="center",
                    color=color_txt, fontsize=10.5, fontweight="bold",
                )

        eje.set_xticks([0, 1])
        eje.set_xticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_yticks([0, 1])
        eje.set_yticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_xlabel("Predicción del sistema", fontsize=10.5, fontweight="bold")
        eje.set_ylabel("Etiqueta real (GT)", fontsize=10.5, fontweight="bold")

        auc_txt = f" | AUC={roc['auc']:.3f}" if (roc is not None and not np.isnan(roc["auc"])) else ""
        eje.set_title(
            f"{nombre} (CDR ≥ {c['umbral_cdr']:.3f})\n"
            f"Exact.={100 * c['exactitud']:.1f}% | Sens.={100 * c['sensibilidad']:.1f}% | "
            f"Esp.={100 * c['especificidad']:.1f}%{auc_txt}",
            fontsize=10,
        )

    figura.suptitle(titulo, fontsize=12.5, fontweight="bold", y=1.01)
    figura.tight_layout()
    return figura


# --- Orquestador de figuras ---

def crearFiguras(img_rgb, loc, otsu, hough, metricas_otsu=None, metricas_hough=None, config=None):
    """Construye las 6 figuras completas del flujo para mostrar por pantalla y guardar en disco."""
    config = config or {}
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(img_rgb, loc, config),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsu, config),
        "3_preprocesado_y_segmentacion_copa.png": crearFiguraCopaOtsu(loc, otsu, config),
        "4_bordes_y_hough.png": crearFiguraBordesYHough(hough, otsu=otsu),
        "5_hough_vs_gt.png": crearFiguraHoughVsGt(loc, hough),
        "6_validacion_fronteras.png": crearFiguraValidacionFronteras(loc, otsu, hough, metricas_otsu, metricas_hough),
    }
