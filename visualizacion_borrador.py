import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from auxiliares_borrador import dibujarElipse
from metricas import mapaErrorFrontera


# ==============================================================================
# UTILIDADES DE VISUALIZACIÓN
# ==============================================================================
def finalizarFigura(fig, axes):
    for ax in np.ravel(axes):
        ax.axis("off")
    fig.tight_layout()
    return fig


def combinarMascarasVis(disco, copa):
    """Convierte dos máscaras binarias (disco, copa) a imagen gris (0, 128, 255)."""
    vis = np.zeros_like(disco, dtype=np.uint8)
    vis[disco == 1] = 128
    vis[copa == 1] = 255
    return vis


def anadirLeyenda(ax, etiqueta_disco, etiqueta_copa):
    leyenda = [
        Line2D([0], [0], color=(1, 1, 0), lw=2, label=etiqueta_disco),
        Line2D([0], [0], color=(0, 1, 1), lw=2, label=etiqueta_copa),
        Line2D([0], [0], color=(1, 0, 1), lw=2, label="Ref. Disco"),
        Line2D([0], [0], color=(0, 1, 0), lw=2, label="Ref. Copa"),
    ]
    ax.legend(handles=leyenda, loc="upper right", fontsize=9, framealpha=0.85)


def dibujarPanelFrontera(ax, roi_rgb, pred_roi, gt_roi, metricas_est, titulo, vmax=40.0):
    """Dibuja la frontera GT (blanco) y la frontera predicha coloreada según su error en píxeles."""
    mapa, _, frontera_gt = mapaErrorFrontera(pred_roi, gt_roi)

    # Fondo atenuado para que destaquen las fronteras
    ax.imshow((roi_rgb.astype(np.float32) * 0.45).astype(np.uint8))

    ys_g, xs_g = np.nonzero(frontera_gt)
    if xs_g.size > 0:
        ax.scatter(xs_g, ys_g, c="white", s=3, linewidths=0, label="Frontera GT")

    ys_p, xs_p = np.nonzero(~np.isnan(mapa))
    sc = None
    if xs_p.size > 0:
        sc = ax.scatter(
            xs_p, ys_p, c=mapa[ys_p, xs_p],
            cmap="RdYlGn_r", vmin=0.0, vmax=vmax,
            s=5, linewidths=0, label="Frontera Pred. (error px)",
        )

    tol = metricas_est["tolerancia_px"]
    ax.set_title(
        f"{titulo}\n"
        f"Dice={metricas_est['dice']:.3f} | ASSD={metricas_est['assd_px']:.1f}px | "
        f"HD95={metricas_est['hd95_px']:.1f}px | BF@{tol:.0f}px={metricas_est['bf_score']:.3f}",
        fontsize=10,
    )
    return sc


# ==============================================================================
# FIGURA 1: TODOS LOS CANALES, CORRECCIÓN GAUSS FOV Y LOCALIZACIÓN DE ROI
# ==============================================================================
def crearFiguraCanalesYRoi(img_rgb, loc, cfg):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["bbox"]

    img_roi_loc = img_rgb.copy()
    cv2.rectangle(img_roi_loc, (x1, y1), (x2, y2), (0, 255, 255), 8)
    cv2.circle(img_roi_loc, (cx, cy), 15, (255, 0, 0), -1)

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), num="1. Canales RGB, corrección de iluminación y ROI")
    paneles = [
        (img_rgb, "Original (RGB)", None),
        (loc["r"], "Canal R original", "gray"),
        (loc["g"], "Canal G original", "gray"),
        (loc["b"], "Canal B original", "gray"),
        (loc["fondo_r"], f"Fondo R estimado (Gauss FOV σ={cfg['sigma_fondo']})", "gray"),
        (loc["r_corr"], "Canal R corregido (R - fondo + 128)", "gray"),
        (loc["suavizado"], f"Mapa localización (G+R)/2 + Gauss σ={cfg['sigma_gauss']}", "inferno"),
        (img_roi_loc, f"ROI recortada ({cfg['tam_roi']}×{cfg['tam_roi']})", None),
    ]
    for idx, (ax, (img, titulo, cmap)) in enumerate(zip(axes.ravel(), paneles)):
        ax.imshow(img, cmap=cmap)
        if idx == 6:
            ax.scatter([cx], [cy], c="cyan", s=60, marker="x", linewidths=2)
        ax.set_title(titulo, fontsize=10)

    return finalizarFigura(fig, axes)


# ==============================================================================
# FIGURA 2: SEGMENTACIÓN DEL DISCO (ETAPA 1 COMPLETA)
# ==============================================================================
def crearFiguraDiscoOtsu(loc, otsu, cfg):
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_r, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comp_disco = roi_rgb.copy()
    cv2.drawContours(comp_disco, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comp_disco, contornos_pred_r, -1, (255, 255, 0), 3)

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), num="2. Segmentación del Disco (Otsu y morfología)")
    paneles = [
        (loc["roi_r_orig"], "ROI - Canal R original", "gray", None),
        (loc["roi_r"], "ROI - Canal R corregido (Gauss FOV)", "gray", None),
        (otsu["mascara_r"], f"Otsu Canal R corr. (umbral={otsu['umbral_r']:.0f})", "gray", (0, 1)),
        (otsu["apertura_r_raw"], f"Apertura ({cfg['tam_apertura']}px)", "gray", (0, 1)),
        (otsu["apertura_r"], "Tras limpiarBordes (protege centro)", "gray", (0, 1)),
        (otsu["cierre_r_raw"], f"Cierre morfológico ({cfg['tam_cierre']}px)", "gray", (0, 1)),
        (otsu["cierre_r"], "componentePrincipal (Disco final)", "gray", (0, 1)),
        (comp_disco, "Disco Otsu (amarillo) vs GT (magenta)", None, None),
    ]
    for ax, (img, titulo, cmap, rango) in zip(axes.ravel(), paneles):
        kw = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(titulo, fontsize=10)

    return finalizarFigura(fig, axes)


# ==============================================================================
# FIGURA 3: PREPROCESADO ANTI-SESGO Y SEGMENTACIÓN DE LA COPA (ETAPA 2 COMPLETA)
# ==============================================================================
def crearFiguraCopaOtsu(loc, otsu, cfg):
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_r, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contornos_pred_g, _ = cv2.findContours(otsu["cierre_g"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comp_otsu = roi_rgb.copy()
    cv2.drawContours(comp_otsu, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comp_otsu, contornos_gt_copa, -1, (0, 255, 0), 3)
    cv2.drawContours(comp_otsu, contornos_pred_r, -1, (255, 255, 0), 3)
    cv2.drawContours(comp_otsu, contornos_pred_g, -1, (0, 255, 255), 3)

    # Preparar visualización del plano/rampa ajustada (fondo negro fuera del disco)
    plano = otsu["plano_en_disco"]
    cmap_rampa = plt.cm.inferno.copy()
    cmap_rampa.set_bad(color="black")

    a_pend, b_pend, _ = otsu["rampa_coefs"]
    validos_plano = ~np.isnan(plano)
    if np.any(validos_plano):
        p_min, p_max = float(np.nanmin(plano)), float(np.nanmax(plano))
        titulo_plano = f"Plano ajustado en disco ({p_min:.0f}→{p_max:.0f} | dx={a_pend:+.2f}/px)"
    else:
        titulo_plano = "Plano ajustado en disco"

    canal = cfg["canal_copa"]
    tam_vasos = cfg["tam_cierre_vasos"]
    titulo_vasos = (
        f"Cierre en grises (sin venas, {tam_vasos}px)"
        if tam_vasos and tam_vasos > 0
        else "Sin cierre en grises (desactivado)"
    )
    titulo_prep = (
        "Sin venas y sin rampa (entrada Otsu)"
        if cfg["quitar_rampa_copa"]
        else "Sin restar rampa (entrada Otsu)"
    )

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), num="3. Preprocesado anti-sesgo y segmentación de la Copa")

    # Fila 1: Preprocesado de la copa paso a paso (canal -> sin venas -> plano -> sin rampa)
    axes[0, 0].imshow(otsu["canal_copa_base_disco"], cmap="gray")
    axes[0, 0].set_title(f"Canal base {canal} dentro del disco", fontsize=10)

    axes[0, 1].imshow(otsu["canal_copa_sin_vasos_disco"], cmap="gray")
    axes[0, 1].set_title(titulo_vasos, fontsize=10)

    im_plano = axes[0, 2].imshow(plano, cmap=cmap_rampa)
    axes[0, 2].set_title(titulo_plano, fontsize=10)
    if np.any(validos_plano):
        cbar = fig.colorbar(im_plano, ax=axes[0, 2], fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=8)

    axes[0, 3].imshow(otsu["roi_copa_prep"], cmap="gray")
    axes[0, 3].set_title(titulo_prep, fontsize=10)

    # Fila 2: Otsu + limpieza morfológica + comparación conjunta contra GT
    axes[1, 0].imshow(otsu["mascara_g"], cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"Otsu Copa (umbral={otsu['umbral_g']:.0f})", fontsize=10)

    axes[1, 1].imshow(otsu["apertura_g"], cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title(f"Apertura ({cfg['tam_apertura']}px) + limpiarBordes", fontsize=10)

    axes[1, 2].imshow(otsu["cierre_g"], cmap="gray", vmin=0, vmax=1)
    axes[1, 2].set_title(f"Cierre ({cfg['tam_cierre']}px) + comp. principal", fontsize=10)

    axes[1, 3].imshow(comp_otsu)
    axes[1, 3].set_title("Comparación Otsu (Disco + Copa) vs GT", fontsize=10)
    anadirLeyenda(axes[1, 3], "Pred. Disco (Otsu R)", f"Pred. Copa (Otsu {canal})")

    return finalizarFigura(fig, axes)


# ==============================================================================
# FIGURA 4: BORDES BINARIOS, GUÍA Y AJUSTE DE ELIPSES DE HOUGH
# ==============================================================================
def crearFiguraBordesYHough(hough):
    lado = hough["lado_guia"]
    cond = ">=" if lado == "derecha" else "<="

    bordes_r_full_vis = cv2.cvtColor(hough["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    bordes_r_mitad_vis = cv2.cvtColor(hough["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(bordes_r_mitad_vis, (hough["x_corte_r"], 0), (hough["x_corte_r"], bordes_r_mitad_vis.shape[0] - 1), (255, 0, 0), 2)
    bordes_r_vis = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(bordes_r_vis, hough["elipse_disco"], (255, 255, 0), grosor=3)

    bordes_g_full_vis = cv2.cvtColor(hough["bordes_g"] * 255, cv2.COLOR_GRAY2RGB)
    bordes_g_mitad_vis = cv2.cvtColor(hough["bordes_g_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    if hough["espejo_copa"] and hough["x_corte_g"] is not None:
        cv2.line(bordes_g_mitad_vis, (hough["x_corte_g"], 0), (hough["x_corte_g"], bordes_g_mitad_vis.shape[0] - 1), (255, 0, 0), 2)
        titulo_g_mitad = f"Mitad {lado} Copa (x {cond} {hough['x_corte_g']})"
        titulo_g_guia = "Guía simétrica + Hough Elipse (Copa)"
    else:
        titulo_g_mitad = "Borde usado en Copa (sin espejo)"
        titulo_g_guia = "Contorno completo + Hough Elipse (Copa)"

    bordes_g_vis = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(bordes_g_vis, hough["elipse_copa"], (0, 255, 255), grosor=3)

    fig, axes = plt.subplots(2, 4, figsize=(20, 9), num="4. Bordes binarios y ajuste de elipses (Hough)")
    paneles = [
        (bordes_r_full_vis, "Borde binario completo Disco", None, None),
        (bordes_r_mitad_vis, f"Mitad {lado} Disco (x {cond} {hough['x_corte_r']})", None, None),
        (bordes_r_vis, "Guía simétrica + Hough Elipse (Disco)", None, None),
        (hough["mascara_elip_r"], "Máscara Elipse Hough (Disco)", "gray", (0, 1)),
        (bordes_g_full_vis, "Borde binario completo Copa", None, None),
        (bordes_g_mitad_vis, titulo_g_mitad, None, None),
        (bordes_g_vis, titulo_g_guia, None, None),
        (hough["mascara_elip_g"], "Máscara Elipse Hough (Copa)", "gray", (0, 1)),
    ]
    for ax, (img, titulo, cmap, rango) in zip(axes.ravel(), paneles):
        kw = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(titulo, fontsize=10)

    return finalizarFigura(fig, axes)


# ==============================================================================
# FIGURA 5: COMPARACIÓN FINAL HOUGH ELIPSES VS GROUND TRUTH
# ==============================================================================
def crearFiguraHoughVsGt(loc, hough):
    roi_rgb = loc["roi_rgb"]
    contornos_gt_disco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos_gt_copa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    roi_gt_vis = combinarMascarasVis(loc["roi_gt_disco"], loc["roi_gt_copa"])
    elip_vis = combinarMascarasVis(hough["mascara_elip_r"], hough["mascara_elip_g"])

    comp_elip = roi_rgb.copy()
    cv2.drawContours(comp_elip, contornos_gt_disco, -1, (255, 0, 255), 3)
    cv2.drawContours(comp_elip, contornos_gt_copa, -1, (0, 255, 0), 3)
    dibujarElipse(comp_elip, hough["elipse_disco"], (255, 255, 0), grosor=3)
    dibujarElipse(comp_elip, hough["elipse_copa"], (0, 255, 255), grosor=3)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), num="5. Hough Elipses vs Ground Truth (ROI)")
    axes[0].imshow(roi_gt_vis, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Ground Truth (Disco gris, Copa blanca)")
    axes[1].imshow(elip_vis, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Hough Elipses (Disco gris, Copa blanca)")
    axes[2].imshow(comp_elip)
    axes[2].set_title("Comparación de bordes: Hough Elipses vs GT")
    anadirLeyenda(axes[2], "Hough Elipse Disco", "Hough Elipse Copa")

    return finalizarFigura(fig, axes)


# ==============================================================================
# FIGURA 6: VALIDACIÓN DE FRONTERAS (MAPA DE ERROR EN PÍXELES)
# ==============================================================================
def crearFiguraValidacionFronteras(loc, otsu, hough, m_otsu, m_hough):
    if m_otsu is None or m_hough is None:
        return None

    roi_rgb = loc["roi_rgb"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), num="6. Validación de fronteras (Error en píxeles)")
    paneles = [
        (axes[0, 0], otsu["cierre_r"], loc["roi_gt_disco"], m_otsu["disco"], "Disco — Otsu (Cierre)"),
        (axes[0, 1], hough["mascara_elip_r"], loc["roi_gt_disco"], m_hough["disco"], "Disco — Hough Elipses"),
        (axes[1, 0], otsu["cierre_g"], loc["roi_gt_copa"], m_otsu["copa"], "Copa — Otsu (Cierre)"),
        (axes[1, 1], hough["mascara_elip_g"], loc["roi_gt_copa"], m_hough["copa"], "Copa — Hough Elipses"),
    ]
    sc_ref = None
    for ax, pred_roi, gt_roi, met, titulo in paneles:
        sc = dibujarPanelFrontera(ax, roi_rgb, pred_roi, gt_roi, met, titulo, vmax=40.0)
        if sc is not None:
            sc_ref = sc
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 0.92, 1])
    if sc_ref is not None:
        cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(sc_ref, cax=cbar_ax)
        cbar.set_label("Distancia a frontera GT (píxeles)")

    return fig


# ==============================================================================
# ORQUESTADOR PRINCIPAL DE FIGURAS
# ==============================================================================
def crearFiguras(img_rgb, loc, otsu, hough, m_otsu=None, m_hough=None, cfg=None):
    """Construye las 6 figuras completas del flujo para mostrar por pantalla y guardar."""
    cfg = cfg or {}
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(img_rgb, loc, cfg),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsu, cfg),
        "3_preprocesado_y_segmentacion_copa.png": crearFiguraCopaOtsu(loc, otsu, cfg),
        "4_bordes_y_hough.png": crearFiguraBordesYHough(hough),
        "5_hough_vs_gt.png": crearFiguraHoughVsGt(loc, hough),
        "6_validacion_fronteras.png": crearFiguraValidacionFronteras(loc, otsu, hough, m_otsu, m_hough),
    }
