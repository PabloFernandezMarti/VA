import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from auxiliares import dibujarElipse
from metricas import mapaErrorFrontera


'''Oculta los ejes de todos los paneles de una figura y ajusta los margenes.'''
def finalizarFigura(figura, ejes):
    for eje in np.ravel(ejes):
        eje.axis("off")
    figura.tight_layout()
    return figura


'''Combina la mascara del disco (gris 128) y la de la copa (blanco 255) en una sola imagen.'''
def combinarMascarasVis(disco, copa):
    imagenVis = np.zeros_like(disco, dtype=np.uint8)
    imagenVis[disco == 1] = 128
    imagenVis[copa == 1] = 255
    return imagenVis


'''Anade a un panel la leyenda de colores para contornos predichos y de referencia.'''
def anadirLeyenda(eje, etiquetaDisco, etiquetaCopa):
    elementos = [
        Line2D([0], [0], color=(1, 1, 0), lw=2, label=etiquetaDisco),
        Line2D([0], [0], color=(0, 1, 1), lw=2, label=etiquetaCopa),
        Line2D([0], [0], color=(1, 0, 1), lw=2, label="Ref. Disco"),
        Line2D([0], [0], color=(0, 1, 0), lw=2, label="Ref. Copa"),
    ]
    eje.legend(handles=elementos, loc="upper right", fontsize=9, framealpha=0.85)


'''Dibuja el borde real en blanco y el predicho coloreado segun su distancia en pixeles.'''
def dibujarPanelFrontera(eje, roiRgb, predRoi, gtRoi, metricasEst, titulo, errorMax=40.0):
    mapaError, _, fronteraGt = mapaErrorFrontera(predRoi, gtRoi)

    # Oscurecemos la ROI de fondo para que los contornos se distingan bien
    eje.imshow((roiRgb.astype(np.float32) * 0.45).astype(np.uint8))

    filasGt, colsGt = np.nonzero(fronteraGt)
    if colsGt.size > 0:
        eje.scatter(colsGt, filasGt, c="white", s=3, linewidths=0, label="Frontera GT")

    filasPred, colsPred = np.nonzero(~np.isnan(mapaError))
    puntosError = None
    if colsPred.size > 0:
        # Verde indica error pequeno y rojo indica error alto (hasta errorMax pixeles)
        puntosError = eje.scatter(
            colsPred, filasPred, c=mapaError[filasPred, colsPred],
            cmap="RdYlGn_r", vmin=0.0, vmax=errorMax,
            s=5, linewidths=0, label="Frontera Pred. (error px)",
        )

    tol = metricasEst["tolerancia_px"]
    eje.set_title(
        f"{titulo}\n"
        f"Dice={metricasEst['dice']:.3f} | ASSD={metricasEst['assd_px']:.1f}px | "
        f"HD95={metricasEst['hd95_px']:.1f}px | BF@{tol:.0f}px={metricasEst['bf_score']:.3f}",
        fontsize=10,
    )
    return puntosError


'''Crea la figura 1 con los canales RGB, la correccion de fondo en R, el mapa DoG y la ROI.'''
def crearFiguraCanalesYRoi(imgRgb, loc, config):
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]

    # Dibujamos el recuadro de la ROI y el centro encontrado sobre la imagen original
    imgConRoi = imgRgb.copy()
    cv2.rectangle(imgConRoi, (x1, y1), (x2, y2), (0, 255, 255), 8)
    cv2.circle(imgConRoi, (cx, cy), 15, (255, 0, 0), -1)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="1. Canales RGB, correccion de iluminacion y ROI")
    paneles = [
        (imgRgb, "Original (RGB)", None),
        (loc["r"], "Canal R original", "gray"),
        (loc["g"], "Canal G original", "gray"),
        (loc["b"], "Canal B original", "gray"),
        (loc["fondo_r"], f"Fondo R estimado (Gauss FOV sigma={config['sigma_fondo']})", "gray"),
        (loc["r_corr"], "Canal R corregido (R - fondo + 128)", "gray"),
        (loc["suavizado"], f"Mapa DoG (G+R)/2 (sigma={config['sigma_gauss']}-{config['sigma_fondo']})", "inferno"),
        (imgConRoi, f"ROI recortada ({config['tam_roi']}x{config['tam_roi']})", None),
    ]
    for indice, (eje, (imagen, titulo, mapaColor)) in enumerate(zip(ejes.ravel(), paneles)):
        eje.imshow(imagen, cmap=mapaColor)
        if indice == 6:
            eje.scatter([cx], [cy], c="cyan", s=60, marker="x", linewidths=2)
        eje.set_title(titulo, fontsize=10)

    return finalizarFigura(figura, ejes)


'''Crea la figura 2 mostrando paso a paso la segmentacion del disco con Otsu y morfologia.'''
def crearFiguraDiscoOtsu(loc, otsu, config):
    roiRgb = loc["roi_rgb"]
    contornosGtDisco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornosPredDisco, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comparacionDisco = roiRgb.copy()
    cv2.drawContours(comparacionDisco, contornosGtDisco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacionDisco, contornosPredDisco, -1, (255, 255, 0), 3)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="2. Segmentacion del Disco (Otsu y morfologia)")
    paneles = [
        (loc["roi_r_orig"], "ROI - Canal R original", "gray", None),
        (loc["roi_r"], "ROI - Canal R corregido (Gauss FOV)", "gray", None),
        (otsu["mascara_r"], f"Otsu Canal R corr. (umbral={otsu['umbral_r']:.0f})", "gray", (0, 1)),
        (otsu["apertura_r_sin_limpiar"], f"Apertura ({config['tam_apertura']}px)", "gray", (0, 1)),
        (otsu["apertura_r"], "Tras limpiarBordes (protege centro)", "gray", (0, 1)),
        (otsu["cierre_r_sin_filtrar"], f"Cierre morfologico ({config['tam_cierre']}px)", "gray", (0, 1)),
        (otsu["cierre_r"], "componentePrincipal (Disco final)", "gray", (0, 1)),
        (comparacionDisco, "Disco Otsu (amarillo) vs GT (magenta)", None, None),
    ]
    for eje, (imagen, titulo, mapaColor, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapaColor, **opciones)
        eje.set_title(titulo, fontsize=10)

    return finalizarFigura(figura, ejes)


'''Crea la figura 3 con el preprocesado de la copa (sin venas ni rampa) y Otsu en V1.'''
def crearFiguraCopaOtsu(loc, otsu, config):
    roiRgb = loc["roi_rgb"]
    contornosGtDisco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornosGtCopa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornosPredDisco, _ = cv2.findContours(otsu["cierre_r"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contornosPredCopa, _ = cv2.findContours(otsu["cierre_g"], cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    comparacionOtsu = roiRgb.copy()
    cv2.drawContours(comparacionOtsu, contornosGtDisco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacionOtsu, contornosGtCopa, -1, (0, 255, 0), 3)
    cv2.drawContours(comparacionOtsu, contornosPredDisco, -1, (255, 255, 0), 3)
    cv2.drawContours(comparacionOtsu, contornosPredCopa, -1, (0, 255, 255), 3)

    # Pintamos de negro el exterior del disco (valores NaN) al dibujar el plano inclinado
    plano = otsu["plano_en_disco"]
    mapaRampa = plt.cm.inferno.copy()
    mapaRampa.set_bad(color="black")

    pendienteX, _, _ = otsu["coefs_rampa"]
    tienePlano = np.any(~np.isnan(plano))
    if tienePlano:
        valorMin, valorMax = float(np.nanmin(plano)), float(np.nanmax(plano))
        tituloPlano = f"Plano ajustado en disco ({valorMin:.0f}->{valorMax:.0f} | dx={pendienteX:+.2f}/px)"
    else:
        tituloPlano = "Plano ajustado en disco"

    canal = config["canal_copa"]
    tamVasos = config["tam_cierre_vasos"]
    tituloVasos = (
        f"Cierre en grises (sin venas, {tamVasos}px)"
        if tamVasos and tamVasos > 0
        else "Sin cierre en grises (desactivado)"
    )
    tituloPrep = (
        "Sin venas y sin rampa (entrada Otsu)"
        if config["quitar_rampa_copa"]
        else "Sin restar rampa (entrada Otsu)"
    )

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="3. Preprocesado anti-sesgo y segmentacion de la Copa")

    # Fila superior: preprocesado del interior del disco antes de umbralizar
    ejes[0, 0].imshow(otsu["canal_copa_base_disco"], cmap="gray")
    ejes[0, 0].set_title(f"Canal base {canal} dentro del disco", fontsize=10)

    ejes[0, 1].imshow(otsu["canal_copa_sin_vasos_disco"], cmap="gray")
    ejes[0, 1].set_title(tituloVasos, fontsize=10)

    imagenPlano = ejes[0, 2].imshow(plano, cmap=mapaRampa)
    ejes[0, 2].set_title(tituloPlano, fontsize=10)
    if tienePlano:
        barra = figura.colorbar(imagenPlano, ax=ejes[0, 2], fraction=0.046, pad=0.03)
        barra.ax.tick_params(labelsize=8)

    ejes[0, 3].imshow(otsu["roi_copa_preparada"], cmap="gray")
    ejes[0, 3].set_title(tituloPrep, fontsize=10)

    # Fila inferior: umbralizacion de Otsu, limpieza morfologica y comparacion con GT
    ejes[1, 0].imshow(otsu["mascara_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 0].set_title(f"Otsu Copa (umbral={otsu['umbral_g']:.0f})", fontsize=10)

    ejes[1, 1].imshow(otsu["apertura_g"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 1].set_title(f"Apertura ({config['tam_apertura']}px) + limpiarBordes", fontsize=10)

    ejes[1, 2].imshow(otsu["cierre_g"], cmap="gray", vmin=0, vmax=1)
    if config.get("usar_convex_hull_copa", False):
        tituloFinalCopa = "Envolvente convexa (Convex Hull)"
    else:
        tituloFinalCopa = f"Cierre ({config['tam_cierre']}px) + comp. principal"
    ejes[1, 2].set_title(tituloFinalCopa, fontsize=10)

    ejes[1, 3].imshow(comparacionOtsu)
    ejes[1, 3].set_title("Comparacion Otsu (Disco + Copa) vs GT", fontsize=10)
    etiquetaCopaLeyenda = (
        f"Pred. Copa (Convex Hull {canal})"
        if config.get("usar_convex_hull_copa", False)
        else f"Pred. Copa (Otsu {canal})"
    )
    anadirLeyenda(ejes[1, 3], "Pred. Disco (Otsu R)", etiquetaCopaLeyenda)

    return finalizarFigura(figura, ejes)


'''Crea la figura 4 de V1 con los bordes, el reflejo en espejo y las elipses de Hough.'''
def crearFiguraBordesYHough(hough, otsu=None):
    lado = hough["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="

    # Paneles del disco con la linea roja indicando el eje vertical de simetria
    visBordesDisco = cv2.cvtColor(hough["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    visMitadDisco = cv2.cvtColor(hough["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visMitadDisco, (hough["x_corte_r"], 0), (hough["x_corte_r"], visMitadDisco.shape[0] - 1), (255, 0, 0), 2)
    visEspejoDisco = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visEspejoDisco, (hough["x_corte_r"], 0), (hough["x_corte_r"], visEspejoDisco.shape[0] - 1), (255, 0, 0), 1)
    visHoughDisco = cv2.cvtColor(hough["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(visHoughDisco, hough["elipse_disco"], (255, 255, 0), grosor=3)

    # Paneles de la copa (contorno completo o reflejado segun la configuracion)
    visBordesCopa = cv2.cvtColor(hough["bordes_g"] * 255, cv2.COLOR_GRAY2RGB)
    visMitadCopa = cv2.cvtColor(hough["bordes_g_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    visEspejoCopa = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    if hough["espejo_copa"] and hough["x_corte_g"] is not None:
        cv2.line(visMitadCopa, (hough["x_corte_g"], 0), (hough["x_corte_g"], visMitadCopa.shape[0] - 1), (255, 0, 0), 2)
        cv2.line(visEspejoCopa, (hough["x_corte_g"], 0), (hough["x_corte_g"], visEspejoCopa.shape[0] - 1), (255, 0, 0), 1)
        tituloMitadCopa = f"Mitad {lado} Copa (x {condicion} {hough['x_corte_g']})"
        tituloEspejoCopa = "Efecto espejo Copa (guia)"
        tituloHoughCopa = "Hough Elipse sobre guia (Copa)"
    else:
        tituloMitadCopa = "Borde usado en Copa (sin espejo)"
        tituloEspejoCopa = "Contorno guia Copa (sin espejo)"
        tituloHoughCopa = "Contorno + Hough Elipse (Copa)"

    visHoughCopa = cv2.cvtColor(hough["bordes_g_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(visHoughCopa, hough["elipse_copa"], (0, 255, 255), grosor=3)

    if otsu is not None:
        figura, ejes = plt.subplots(2, 6, figsize=(23, 8.2), num="4. Mascara inicial, efecto espejo y ajuste Hough")
        paneles = [
            (otsu["cierre_r"], "1. Mascara inicial Disco (Otsu)", "gray", (0, 1)),
            (visBordesDisco, "2. Borde completo Disco", None, None),
            (visMitadDisco, f"3. Mitad {lado} (x {condicion} {hough['x_corte_r']})", None, None),
            (visEspejoDisco, "4. Efecto espejo (guia simetrica)", None, None),
            (visHoughDisco, "5. Ajuste Hough (Disco)", None, None),
            (hough["mascara_elip_r"], "6. Mascara final Hough (Disco)", "gray", (0, 1)),
            (otsu["cierre_g"], "1. Mascara inicial Copa", "gray", (0, 1)),
            (visBordesCopa, "2. Borde completo Copa", None, None),
            (visMitadCopa, f"3. {tituloMitadCopa}", None, None),
            (visEspejoCopa, f"4. {tituloEspejoCopa}", None, None),
            (visHoughCopa, f"5. {tituloHoughCopa}", None, None),
            (hough["mascara_elip_g"], "6. Mascara final Hough (Copa)", "gray", (0, 1)),
        ]
    else:
        figura, ejes = plt.subplots(2, 5, figsize=(21, 8.5), num="4. Bordes, efecto espejo y ajuste de elipses (Hough)")
        paneles = [
            (visBordesDisco, "Borde binario completo Disco", None, None),
            (visMitadDisco, f"Mitad {lado} Disco (x {condicion} {hough['x_corte_r']})", None, None),
            (visEspejoDisco, "Efecto espejo Disco (guia simetrica)", None, None),
            (visHoughDisco, "Guia simetrica + Hough Elipse (Disco)", None, None),
            (hough["mascara_elip_r"], "Mascara Elipse Hough (Disco)", "gray", (0, 1)),
            (visBordesCopa, "Borde binario completo Copa", None, None),
            (visMitadCopa, tituloMitadCopa, None, None),
            (visEspejoCopa, tituloEspejoCopa, None, None),
            (visHoughCopa, tituloHoughCopa, None, None),
            (hough["mascara_elip_g"], "Mascara Elipse Hough (Copa)", "gray", (0, 1)),
        ]

    for eje, (imagen, titulo, mapaColor, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapaColor, **opciones)
        eje.set_title(titulo, fontsize=9.5)

    return finalizarFigura(figura, ejes)


'''Crea la figura 3 de V2 mostrando el ajuste de la elipse del disco paso a paso.'''
def crearFiguraHoughDiscoV2(otsuDisco, houghDisco):
    lado = houghDisco["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="
    xCorte = houghDisco["x_corte_r"]

    visBordes = cv2.cvtColor(houghDisco["bordes_r"] * 255, cv2.COLOR_GRAY2RGB)
    visMitad = cv2.cvtColor(houghDisco["bordes_r_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visMitad, (xCorte, 0), (xCorte, visMitad.shape[0] - 1), (255, 0, 0), 2)

    visEspejo = cv2.cvtColor(houghDisco["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visEspejo, (xCorte, 0), (xCorte, visEspejo.shape[0] - 1), (255, 0, 0), 1)

    visHough = cv2.cvtColor(houghDisco["bordes_r_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(visHough, houghDisco["elipse_disco"], (255, 255, 0), grosor=3)

    figura, ejes = plt.subplots(2, 3, figsize=(16.5, 10), num="3. Disco: mascara inicial, efecto espejo y ajuste Hough")
    paneles = [
        (otsuDisco["cierre_r"], "1. Mascara inicial del disco (Otsu + cierre)", "gray", (0, 1)),
        (visBordes, "2. Contorno binario completo (1 px)", None, None),
        (visMitad, f"3. Mitad limpia {lado} (x {condicion} {xCorte})", None, None),
        (visEspejo, "4. Efecto espejo (guia simetrica reflejada)", None, None),
        (visHough, "5. Ajuste de elipse por Hough sobre guia", None, None),
        (houghDisco["mascara_elip_r"], "6. Mascara final del disco (Elipse Hough)", "gray", (0, 1)),
    ]
    for eje, (imagen, titulo, mapaColor, rango) in zip(ejes.ravel(), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapaColor, **opciones)
        eje.set_title(titulo, fontsize=10.5)

    return finalizarFigura(figura, ejes)


'''Crea la figura 5 comparando las mascaras y elipses finales frente al Ground Truth.'''
def crearFiguraHoughVsGt(loc, hough):
    roiRgb = loc["roi_rgb"]
    contornosGtDisco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornosGtCopa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mascaraGtVis = combinarMascarasVis(loc["roi_gt_disco"], loc["roi_gt_copa"])
    mascaraElipVis = combinarMascarasVis(hough["mascara_elip_r"], hough["mascara_elip_g"])

    comparacionElipses = roiRgb.copy()
    cv2.drawContours(comparacionElipses, contornosGtDisco, -1, (255, 0, 255), 3)
    cv2.drawContours(comparacionElipses, contornosGtCopa, -1, (0, 255, 0), 3)
    dibujarElipse(comparacionElipses, hough["elipse_disco"], (255, 255, 0), grosor=3)
    dibujarElipse(comparacionElipses, hough["elipse_copa"], (0, 255, 255), grosor=3)

    figura, ejes = plt.subplots(1, 3, figsize=(18, 6), num="5. Hough Elipses vs Ground Truth (ROI)")
    ejes[0].imshow(mascaraGtVis, cmap="gray", vmin=0, vmax=255)
    ejes[0].set_title("Ground Truth (Disco gris, Copa blanca)")
    ejes[1].imshow(mascaraElipVis, cmap="gray", vmin=0, vmax=255)
    ejes[1].set_title("Hough Elipses (Disco gris, Copa blanca)")
    ejes[2].imshow(comparacionElipses)
    ejes[2].set_title("Comparacion de bordes: Hough Elipses vs GT")
    anadirLeyenda(ejes[2], "Hough Elipse Disco", "Hough Elipse Copa")

    return finalizarFigura(figura, ejes)


'''Crea la figura 6 de V1 con los mapas de error en pixeles sobre las fronteras de disco y copa.'''
def crearFiguraValidacionFronteras(loc, otsu, hough, metricasOtsu, metricasHough):
    if metricasOtsu is None or metricasHough is None:
        return None

    roiRgb = loc["roi_rgb"]
    figura, ejes = plt.subplots(2, 2, figsize=(14, 12), num="6. Validacion de fronteras (Error en pixeles)")
    paneles = [
        (ejes[0, 0], otsu["cierre_r"], loc["roi_gt_disco"], metricasOtsu["disco"], "Disco - Otsu (Cierre)"),
        (ejes[0, 1], hough["mascara_elip_r"], loc["roi_gt_disco"], metricasHough["disco"], "Disco - Hough Elipses"),
        (ejes[1, 0], otsu["cierre_g"], loc["roi_gt_copa"], metricasOtsu["copa"], "Copa - Otsu (Cierre)"),
        (ejes[1, 1], hough["mascara_elip_g"], loc["roi_gt_copa"], metricasHough["copa"], "Copa - Hough Elipses"),
    ]
    mapaColorRef = None
    for eje, predRoi, gtRoi, metrica, titulo in paneles:
        puntos = dibujarPanelFrontera(eje, roiRgb, predRoi, gtRoi, metrica, titulo, errorMax=40.0)
        if puntos is not None:
            mapaColorRef = puntos
        eje.axis("off")

    # Reservamos espacio a la derecha para la barra de color compartida
    figura.tight_layout(rect=[0, 0, 0.92, 1])
    if mapaColorRef is not None:
        ejeBarra = figura.add_axes([0.93, 0.15, 0.02, 0.7])
        barraColor = figura.colorbar(mapaColorRef, cax=ejeBarra)
        barraColor.set_label("Distancia a frontera GT (pixeles)")

    return figura


'''Imprime por consola un titulo de seccion destacado con lineas separadoras.'''
def imprimirSeccion(titulo, ancho=100):
    print("\n" + "=" * ancho)
    print(f"  {titulo}")
    print("=" * ancho)


'''Imprime una tabla formateada por consola; un elemento None inserta una linea divisoria.'''
def imprimirTabla(cabeceras, filas, alineaciones=None):
    if alineaciones is None:
        alineaciones = ["<"] * len(cabeceras)

    # Calculamos el ancho maximo de cada columna
    anchos = [len(str(c)) for c in cabeceras]
    for fila in filas:
        if fila is None:
            continue
        for i, valor in enumerate(fila):
            anchos[i] = max(anchos[i], len(str(valor)))

    bordeFino = "+" + "+".join("-" * (w + 2) for w in anchos) + "+"
    bordeCabecera = "+" + "+".join("=" * (w + 2) for w in anchos) + "+"

    def formatearFila(celdas):
        partes = [f" {str(v):{a}{w}} " for v, a, w in zip(celdas, alineaciones, anchos)]
        return "|" + "|".join(partes) + "|"

    print(bordeFino)
    print(formatearFila(cabeceras))
    print(bordeCabecera)
    for fila in filas:
        if fila is None:
            print(bordeFino)
        else:
            print(formatearFila(fila))
    print(bordeFino)


'''Crea la figura 4 de V2 con los radios muestreados y las curvas de intensidad RGB y GB.'''
def crearFiguraPerfilesRadialesCopa(loc, houghDisco, copaRadial, config):
    roiRgb = loc["roi_rgb"]
    perfiles = copaRadial["perfiles"]
    elipseDisco = houghDisco["elipse_disco"]
    elipseCopa = copaRadial["elipse_copa"]
    ratioMed = copaRadial["ratio_mediana"]

    figura, ejes = plt.subplots(2, 2, figsize=(16, 11), num="4. Deteccion de Copa por Perfiles Radiales RGB (V2)")

    # Panel 1: ROI con los radios trazados y los puntos de corte encontrados
    ejeImg = ejes[0, 0]
    imgRadios = roiRgb.copy()
    contornosGtCopa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(imgRadios, contornosGtCopa, -1, (0, 255, 0), 2)
    dibujarElipse(imgRadios, elipseDisco, (255, 255, 0), grosor=2)
    dibujarElipse(imgRadios, elipseCopa, (0, 255, 255), grosor=3)
    ejeImg.imshow(imgRadios)

    if elipseDisco is not None:
        xc, yc = elipseDisco[0], elipseDisco[1]
        for perfil in perfiles:
            ejeImg.plot([xc, perfil["x_fin"]], [yc, perfil["y_fin"]], color="white", lw=1.0, alpha=0.65)
            ejeImg.scatter([perfil["x_copa"]], [perfil["y_copa"]], c="cyan", s=28, edgecolors="black", linewidths=0.5, zorder=5)
        ejeImg.scatter([xc], [yc], c="yellow", s=90, marker="*", edgecolors="black", zorder=6)

    ejeImg.set_title(
        f"Radios en mitad {copaRadial['lado_radios']} ({len(perfiles)} radios) | "
        f"Ratio copa/disco = {ratioMed:.3f}",
        fontsize=10,
    )
    anadirLeyenda(ejeImg, "Elipse Disco", "Copa Radial RGB")
    ejeImg.axis("off")

    if not perfiles:
        for eje in (ejes[0, 1], ejes[1, 0], ejes[1, 1]):
            eje.axis("off")
        figura.tight_layout()
        return figura

    rNorm = perfiles[0]["r_norm"]

    # Panel 2: mediana de los canales R, G y B a lo largo del radio normalizado
    ejeRgb = ejes[0, 1]
    medR = np.median([p["R_limpio"] for p in perfiles], axis=0)
    medG = np.median([p["G_limpio"] for p in perfiles], axis=0)
    medB = np.median([p["B_limpio"] for p in perfiles], axis=0)

    ejeRgb.axvspan(0.78, 0.92, color="orange", alpha=0.18, label="Zona estable del rim (0.78-0.92)")
    ejeRgb.plot(rNorm, medR, color="red", lw=2.2, label="Canal R (sin venas)")
    ejeRgb.plot(rNorm, medG, color="green", lw=2.2, label="Canal G (sin venas)")
    ejeRgb.plot(rNorm, medB, color="blue", lw=2.2, label="Canal B (sin venas)")
    ejeRgb.axvline(ratioMed, color="darkcyan", ls="--", lw=2.0, label=f"Borde copa detectado ({ratioMed:.2f})")
    ejeRgb.set_title("Patron radial RGB mediano (centro del disco = 0 -> borde = 1)", fontsize=10)
    ejeRgb.set_xlabel("Radio normalizado (r / R_disco)")
    ejeRgb.set_ylabel("Intensidad (0-255)")
    ejeRgb.set_xlim(0.0, 1.0)
    ejeRgb.grid(True, alpha=0.3)
    ejeRgb.legend(loc="lower left", fontsize=8)

    # Panel 3: curvas individuales (G+B)/2 de cada radio y su mediana
    ejeGb = ejes[1, 0]
    medGb = np.median([p["GB_limpio"] for p in perfiles], axis=0)
    ejeGb.axvspan(0.78, 0.92, color="orange", alpha=0.18, label="Zona estable del rim")
    for perfil in perfiles:
        ejeGb.plot(rNorm, perfil["GB_limpio"], color="steelblue", lw=1.0, alpha=0.45)
        ejeGb.scatter([perfil["radio_rel"]], [perfil["umbral"]], color="darkcyan", s=18, alpha=0.7)
    ejeGb.plot(rNorm, medGb, color="navy", lw=2.5, label="Mediana (G+B)/2")
    ejeGb.axvline(ratioMed, color="darkcyan", ls="--", lw=2.0, label=f"Mediana corte ({ratioMed:.2f})")
    ejeGb.set_title("Perfiles individuales (G+B)/2 y corte desde el rim hacia el centro", fontsize=10)
    ejeGb.set_xlabel("Radio normalizado (r / R_disco)")
    ejeGb.set_ylabel("Intensidad (G + B) / 2")
    ejeGb.set_xlim(0.0, 1.0)
    ejeGb.grid(True, alpha=0.3)
    ejeGb.legend(loc="lower left", fontsize=8)

    # Panel 4: efecto del cierre 1D sobre el radio mas afectado por venas
    ejeVenas = ejes[1, 1]
    masVenas = max(perfiles, key=lambda p: float(np.max(p["G_limpio"] - p["G"])))
    gbCrudo = 0.5 * (masVenas["G"] + masVenas["B"])
    ejeVenas.plot(rNorm, gbCrudo, color="gray", lw=1.5, ls=":", label="Perfil (G+B)/2 original (con venas)")
    ejeVenas.plot(rNorm, masVenas["GB_limpio"], color="teal", lw=2.2, label=f"Tras cierre 1D ({config.get('tam_cierre_1d', 11)} muestras)")
    ejeVenas.axhline(masVenas["nivel_rim"], color="orange", ls="--", lw=1.3, label=f"Nivel estable rim ({masVenas['nivel_rim']:.0f})")
    ejeVenas.axhline(masVenas["umbral"], color="crimson", ls="-.", lw=1.3, label=f"Umbral corte ({masVenas['umbral']:.0f})")
    ejeVenas.axvline(masVenas["radio_rel"], color="darkcyan", ls="--", lw=1.8, label=f"Corte en este radio ({masVenas['radio_rel']:.2f})")
    ejeVenas.set_title(f"Efecto del cierre 1D y umbral (radio a {masVenas['angulo_deg']:.0f} grados)", fontsize=10)
    ejeVenas.set_xlabel("Radio normalizado (r / R_disco)")
    ejeVenas.set_ylabel("Intensidad (G + B) / 2")
    ejeVenas.set_xlim(0.0, 1.0)
    ejeVenas.grid(True, alpha=0.3)
    ejeVenas.legend(loc="lower left", fontsize=8)

    figura.tight_layout()
    return figura


'''Crea la figura 6 de V2 con el error en pixeles en las fronteras de disco y copa.'''
def crearFiguraValidacionFronterasV2(loc, otsuDisco, houghDisco, copaRadial, metricasOtsuDisco, metricasFinal):
    if metricasFinal is None:
        return None

    roiRgb = loc["roi_rgb"]
    figura, ejes = plt.subplots(1, 3, figsize=(19, 6), num="6. Validacion de fronteras (V2 - Error en pixeles)")
    paneles = [
        (ejes[0], otsuDisco["cierre_r"], loc["roi_gt_disco"], metricasOtsuDisco["disco"], "Disco - Otsu (Cierre)"),
        (ejes[1], houghDisco["mascara_elip_r"], loc["roi_gt_disco"], metricasFinal["disco"], "Disco - Hough Elipses"),
        (ejes[2], copaRadial["mascara_copa"], loc["roi_gt_copa"], metricasFinal["copa"], "Copa - Perfiles Radiales RGB"),
    ]
    mapaColorRef = None
    for eje, predRoi, gtRoi, metrica, titulo in paneles:
        puntos = dibujarPanelFrontera(eje, roiRgb, predRoi, gtRoi, metrica, titulo, errorMax=40.0)
        if puntos is not None:
            mapaColorRef = puntos
        eje.axis("off")

    figura.tight_layout(rect=[0, 0, 0.93, 1])
    if mapaColorRef is not None:
        ejeBarra = figura.add_axes([0.94, 0.15, 0.015, 0.7])
        barraColor = figura.colorbar(mapaColorRef, cax=ejeBarra)
        barraColor.set_label("Distancia a frontera GT (pixeles)")

    return figura


'''Genera el diccionario con las 6 figuras completas de la Variante 2.'''
def crearFigurasV2(imgRgb, loc, otsuDisco, houghDisco, copaRadial, metricasOtsuDisco=None, metricasFinal=None, config=None):
    config = config or {}
    houghComb = {
        "elipse_disco": houghDisco["elipse_disco"],
        "elipse_copa": copaRadial["elipse_copa"],
        "mascara_elip_r": houghDisco["mascara_elip_r"],
        "mascara_elip_g": copaRadial["mascara_copa"],
    }
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(imgRgb, loc, config),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsuDisco, config),
        "3_espejo_y_hough_disco.png": crearFiguraHoughDiscoV2(otsuDisco, houghDisco),
        "4_perfiles_radiales_rgb_copa.png": crearFiguraPerfilesRadialesCopa(loc, houghDisco, copaRadial, config),
        "5_resultado_vs_gt.png": crearFiguraHoughVsGt(loc, houghComb),
        "6_validacion_fronteras.png": crearFiguraValidacionFronterasV2(
            loc, otsuDisco, houghDisco, copaRadial, metricasOtsuDisco, metricasFinal,
        ),
    }


'''Dibuja la curva ROC para uno o varios lotes marcando el punto de corte elegido.'''
def crearFiguraCurvaRoc(curvasPorLote, titulo="Curva ROC - Deteccion de Glaucoma por CDR"):
    figura, eje = plt.subplots(figsize=(8.2, 6.5), num=titulo)
    eje.plot([0.0, 1.0], [0.0, 1.0], color="gray", ls="--", lw=1.4, label="Azar (ROC-AUC = 0.500)")

    paleta = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, item in enumerate(curvasPorLote):
        color = paleta[idx % len(paleta)]
        roc = item["roc"]
        clas = item["clasificacion"]
        nombre = item["nombre"]
        etiqueta = f"{nombre} (ROC-AUC = {roc['auc']:.3f})"
        eje.plot(roc["fpr"], roc["tpr"], color=color, lw=2.4, label=etiqueta)

        # Marcamos sobre la curva el punto exacto correspondiente al umbral de CDR
        if clas is not None and not np.isnan(clas["sensibilidad"]) and not np.isnan(clas["especificidad"]):
            fprOp = 1.0 - clas["especificidad"]
            tprOp = clas["sensibilidad"]
            eje.scatter(
                [fprOp], [tprOp],
                color=color, s=85, zorder=6, edgecolors="black", linewidths=1.1,
                label=(
                    f"  Punto {nombre} (CDR >= {clas['umbral_cdr']:.3f}: "
                    f"Sens={100 * tprOp:.1f}%, Esp={100 * clas['especificidad']:.1f}%)"
                ),
            )

    eje.set_xlim(-0.02, 1.02)
    eje.set_ylim(-0.02, 1.04)
    eje.set_xlabel("Tasa de Falsos Positivos (FPR = 1 - Especificidad)", fontsize=10.5)
    eje.set_ylabel("Tasa de Verdaderos Positivos (TPR = Sensibilidad)", fontsize=10.5)
    eje.set_title(titulo, fontsize=12, fontweight="bold")
    eje.grid(True, linestyle=":", alpha=0.55)
    eje.legend(loc="lower right", fontsize=8.8, frameon=True, framealpha=0.92)
    figura.tight_layout()
    return figura


'''Dibuja la matriz de confusion (VP, VN, FP, FN) con conteos y porcentajes por lote.'''
def crearFiguraMatrizConfusion(lotesClasificacion, titulo="Matriz de Confusion - Deteccion de Glaucoma"):
    numLotes = len(lotesClasificacion)
    ancho = 6.2 * numLotes + 0.8
    figura, ejes = plt.subplots(1, numLotes, figsize=(ancho, 5.6), num=titulo)
    if numLotes == 1:
        ejes = [ejes]

    for eje, item in zip(ejes, lotesClasificacion):
        clas = item["clasificacion"]
        roc = item.get("roc")
        nombre = item["nombre"]

        # Filas: clase real [Ojo sano, Glaucoma]; Columnas: prediccion [Ojo sano, Glaucoma]
        matrizPct = np.array([
            [clas["pct_vn_clase"], clas["pct_fp_clase"]],
            [clas["pct_fn_clase"], clas["pct_vp_clase"]],
        ], dtype=np.float64)
        etiquetasCelda = [
            [
                ("VN", clas["vn"], clas["pct_vn_clase"], clas["pct_vn_total"]),
                ("FP", clas["fp"], clas["pct_fp_clase"], clas["pct_fp_total"]),
            ],
            [
                ("FN", clas["fn"], clas["pct_fn_clase"], clas["pct_fn_total"]),
                ("VP", clas["vp"], clas["pct_vp_clase"], clas["pct_vp_total"]),
            ],
        ]

        eje.imshow(matrizPct, cmap="Blues", vmin=0.0, vmax=100.0)
        for fila in range(2):
            for col in range(2):
                sigla, conteo, pctClase, pctTotal = etiquetasCelda[fila][col]
                colorTxt = "white" if matrizPct[fila, col] >= 55.0 else "#1a1a1a"
                texto = (
                    f"{sigla}: {conteo}\n"
                    f"({pctClase:.1f}% clase)\n"
                    f"[{pctTotal:.1f}% total]"
                )
                eje.text(
                    col, fila, texto, ha="center", va="center",
                    color=colorTxt, fontsize=10.5, fontweight="bold",
                )

        eje.set_xticks([0, 1])
        eje.set_xticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_yticks([0, 1])
        eje.set_yticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_xlabel("Prediccion del sistema", fontsize=10.5, fontweight="bold")
        eje.set_ylabel("Etiqueta real (GT)", fontsize=10.5, fontweight="bold")

        aucTxt = f" | AUC={roc['auc']:.3f}" if (roc is not None and not np.isnan(roc["auc"])) else ""
        eje.set_title(
            f"{nombre} (CDR >= {clas['umbral_cdr']:.3f})\n"
            f"Exact.={100 * clas['exactitud']:.1f}% | Sens.={100 * clas['sensibilidad']:.1f}% | "
            f"Esp.={100 * clas['especificidad']:.1f}%{aucTxt}",
            fontsize=10,
        )

    figura.suptitle(titulo, fontsize=12.5, fontweight="bold", y=1.01)
    figura.tight_layout()
    return figura


'''Genera el diccionario con las 6 figuras completas de la Variante 1.'''
def crearFiguras(imgRgb, loc, otsu, hough, metricasOtsu=None, metricasHough=None, config=None):
    config = config or {}
    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(imgRgb, loc, config),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(loc, otsu, config),
        "3_preprocesado_y_segmentacion_copa.png": crearFiguraCopaOtsu(loc, otsu, config),
        "4_bordes_y_hough.png": crearFiguraBordesYHough(hough, otsu=otsu),
        "5_hough_vs_gt.png": crearFiguraHoughVsGt(loc, hough),
        "6_validacion_fronteras.png": crearFiguraValidacionFronteras(loc, otsu, hough, metricasOtsu, metricasHough),
    }
