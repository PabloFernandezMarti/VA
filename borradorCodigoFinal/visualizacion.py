import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from auxiliares import (
    SIGMA_DISCO,
    SIGMA_FONDO,
    TAM_APERTURA,
    TAM_CIERRE,
    TAM_ROI,
    TOLERANCIA_FRONTERA_PX,
    cargarEtiquetasIndice,
    dibujarElipse,
)
from metricas import clasificarGlaucomaCdr, mapaErrorFrontera


# ---------------------------------------------------------------- Salida por consola

def imprimirMetricas(nombre, m):
    """Imprime en una linea las metricas de region y de frontera de una estructura."""
    print(f"{nombre:<26}: Dice={m['dice']:.3f} | IoU={m['iou']:.3f} | Prec={m['precision']:.3f} | "
          f"Sens={m['sensibilidad']:.3f} | ASSD={m['assd_px']:.1f} px | HD95={m['hd95_px']:.1f} px | "
          f"HD={m['hd_px']:.1f} px | BF@{TOLERANCIA_FRONTERA_PX:.0f}px={m['bf_score']:.3f}")


def imprimirElipse(nombre, elipse):
    """Imprime centro, semiejes y angulo de una elipse (coordenadas de la ROI)."""
    if elipse is None:
        print(f"{nombre}: no detectada")
        return
    print(f"{nombre}: centro = ({elipse[0]:.1f}, {elipse[1]:.1f}) | semiejes = {elipse[2]:.1f} x {elipse[3]:.1f} px | "
          f"angulo = {elipse[4]:.1f} grados")


def imprimirDiagnostico(nombreImg, cdrPred, umbralCdr):
    """Imprime el diagnostico por CDR y, si se conoce, si coincide con la etiqueta real."""
    _, diagnostico = clasificarGlaucomaCdr(cdrPred, umbralCdr)
    print(f"Diagnostico: CDR = {cdrPred:.3f} (umbral Youden = {umbralCdr:.4f}) -> {diagnostico.upper()}")
    infoGt = cargarEtiquetasIndice().get(nombreImg)
    if infoGt is not None:
        etiquetaReal = "Glaucoma" if infoGt["label"] == 1 else "Ojo sano"
        print(f"Etiqueta real: {etiquetaReal} [{'ACIERTO' if diagnostico == etiquetaReal else 'ERROR'}]")


# ---------------------------------------------------------------- Utilidades de dibujo

def recortar(imagen, cajaRoi):
    x1, y1, x2, y2 = cajaRoi
    return imagen[y1:y2, x1:x2]


def contornos(mascara, modo=cv2.RETR_EXTERNAL):
    return cv2.findContours(mascara, modo, cv2.CHAIN_APPROX_SIMPLE)[0]


def mostrarPaneles(ejes, paneles, tamLetra):
    """Dibuja una lista de paneles (imagen, titulo, mapa de color, rango) sobre los ejes."""
    for eje, (imagen, titulo, mapaColor, rango) in zip(np.ravel(ejes), paneles):
        opciones = {"vmin": rango[0], "vmax": rango[1]} if rango else {}
        eje.imshow(imagen, cmap=mapaColor, **opciones)
        eje.set_title(titulo, fontsize=tamLetra)


def finalizarFigura(figura, ejes):
    for eje in np.ravel(ejes):
        eje.axis("off")
    figura.tight_layout()
    return figura


def combinarMascarasVis(disco, copa):
    """Disco en gris (128) y copa en blanco (255) en una sola imagen."""
    imagenVis = np.zeros_like(disco, dtype=np.uint8)
    imagenVis[disco == 1] = 128
    imagenVis[copa == 1] = 255
    return imagenVis


def anadirLeyenda(eje, etiquetaDisco, etiquetaCopa):
    elementos = [
        Line2D([0], [0], color=(1, 1, 0), lw=2, label=etiquetaDisco),
        Line2D([0], [0], color=(0, 1, 1), lw=2, label=etiquetaCopa),
        Line2D([0], [0], color=(1, 0, 1), lw=2, label="Ref. Disco"),
        Line2D([0], [0], color=(0, 1, 0), lw=2, label="Ref. Copa"),
    ]
    eje.legend(handles=elementos, loc="upper right", fontsize=9, framealpha=0.85)


def panelesEspejoDisco(houghDisco):
    """Imagenes del contorno del disco: completo, mitad limpia, guia reflejada y elipse de Hough."""
    xCorte = houghDisco["x_corte"]
    visBordes = cv2.cvtColor(houghDisco["bordes"] * 255, cv2.COLOR_GRAY2RGB)
    visMitad = cv2.cvtColor(houghDisco["bordes_mitad"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visMitad, (xCorte, 0), (xCorte, visMitad.shape[0] - 1), (255, 0, 0), 2)
    visEspejo = cv2.cvtColor(houghDisco["bordes_guia"] * 255, cv2.COLOR_GRAY2RGB)
    cv2.line(visEspejo, (xCorte, 0), (xCorte, visEspejo.shape[0] - 1), (255, 0, 0), 1)
    visHough = cv2.cvtColor(houghDisco["bordes_guia"] * 255, cv2.COLOR_GRAY2RGB)
    dibujarElipse(visHough, houghDisco["elipse"], (255, 255, 0), grosor=3)
    return visBordes, visMitad, visEspejo, visHough


def dibujarPanelFrontera(eje, roiRgb, predRoi, gtRoi, metricasEst, titulo, errorMax=40.0):
    """Borde real en blanco y borde predicho coloreado segun su distancia en pixeles al real."""
    mapaError, fronteraGt = mapaErrorFrontera(predRoi, gtRoi)

    # Oscurecemos la ROI para que los contornos se distingan bien
    eje.imshow((roiRgb.astype(np.float32) * 0.45).astype(np.uint8))

    filasGt, colsGt = np.nonzero(fronteraGt)
    if colsGt.size > 0:
        eje.scatter(colsGt, filasGt, c="white", s=3, linewidths=0, label="Frontera GT")

    filasPred, colsPred = np.nonzero(~np.isnan(mapaError))
    puntosError = None
    if colsPred.size > 0:
        # Verde = error pequeno, rojo = error alto (hasta errorMax pixeles)
        puntosError = eje.scatter(
            colsPred, filasPred, c=mapaError[filasPred, colsPred],
            cmap="RdYlGn_r", vmin=0.0, vmax=errorMax, s=5, linewidths=0, label="Frontera Pred. (error px)",
        )

    eje.set_title(
        f"{titulo}\n"
        f"Dice={metricasEst['dice']:.3f} | ASSD={metricasEst['assd_px']:.1f}px | "
        f"HD95={metricasEst['hd95_px']:.1f}px | BF@{TOLERANCIA_FRONTERA_PX:.0f}px={metricasEst['bf_score']:.3f}",
        fontsize=10,
    )
    return puntosError


def figuraValidacionFronteras(roiRgb, paneles, filas, columnas, figsize, num, margenDerecho, posBarra):
    """Figura de validacion de fronteras: un panel por (prediccion, GT, metricas, titulo) y barra de color comun."""
    figura, ejes = plt.subplots(filas, columnas, figsize=figsize, num=num)
    mapaColorRef = None
    for eje, (predRoi, gtRoi, metrica, titulo) in zip(np.ravel(ejes), paneles):
        puntos = dibujarPanelFrontera(eje, roiRgb, predRoi, gtRoi, metrica, titulo)
        if puntos is not None:
            mapaColorRef = puntos
        eje.axis("off")

    figura.tight_layout(rect=[0, 0, margenDerecho, 1])
    if mapaColorRef is not None:
        barraColor = figura.colorbar(mapaColorRef, cax=figura.add_axes(posBarra))
        barraColor.set_label("Distancia a frontera GT (pixeles)")
    return figura


# ---------------------------------------------------------------- Figuras comunes

def crearFiguraCanalesYRoi(imgRgb, loc):
    """Figura 1: canales RGB, correccion de fondo en R, mapa DoG y ROI."""
    canalR, canalG, canalB = cv2.split(imgRgb)
    cx, cy = loc["centro"]
    x1, y1, x2, y2 = loc["caja_roi"]

    imgConRoi = imgRgb.copy()
    cv2.rectangle(imgConRoi, (x1, y1), (x2, y2), (0, 255, 255), 8)
    cv2.circle(imgConRoi, (cx, cy), 15, (255, 0, 0), -1)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="1. Canales RGB, correccion de iluminacion y ROI")
    mostrarPaneles(ejes, [
        (imgRgb, "Original (RGB)", None, None),
        (canalR, "Canal R original", "gray", None),
        (canalG, "Canal G original", "gray", None),
        (canalB, "Canal B original", "gray", None),
        (loc["fondo_r"], f"Fondo R estimado (Gauss FOV sigma={SIGMA_FONDO})", "gray", None),
        (loc["r_corr"], "Canal R corregido (R - fondo + 128)", "gray", None),
        (loc["mapa_dog"], f"Mapa DoG (G+R)/2 (sigma={SIGMA_DISCO}-{SIGMA_FONDO})", "inferno", None),
        (imgConRoi, f"ROI recortada ({TAM_ROI}x{TAM_ROI})", None, None),
    ], tamLetra=10)
    ejes[1, 2].scatter([cx], [cy], c="cyan", s=60, marker="x", linewidths=2)
    return finalizarFigura(figura, ejes)


def crearFiguraDiscoOtsu(imgRgb, loc, gtDiscoRoi, disco):
    """Figura 2: segmentacion del disco con Otsu y limpieza morfologica paso a paso."""
    comparacion = loc["roi_rgb"].copy()
    cv2.drawContours(comparacion, contornos(gtDiscoRoi), -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion, contornos(disco["disco"], cv2.RETR_LIST), -1, (255, 255, 0), 3)

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="2. Segmentacion del Disco (Otsu y morfologia)")
    mostrarPaneles(ejes, [
        (recortar(imgRgb[:, :, 0], loc["caja_roi"]), "ROI - Canal R original", "gray", None),
        (loc["roi_r"], "ROI - Canal R corregido (Gauss FOV)", "gray", None),
        (disco["mascara_otsu"], f"Otsu Canal R corr. (umbral={disco['umbral']:.0f})", "gray", (0, 1)),
        (disco["apertura_sin_limpiar"], f"Apertura ({TAM_APERTURA}px)", "gray", (0, 1)),
        (disco["apertura"], "Tras limpiarBordes (protege centro)", "gray", (0, 1)),
        (disco["cierre_sin_filtrar"], f"Cierre morfologico ({TAM_CIERRE}px)", "gray", (0, 1)),
        (disco["disco"], "componentePrincipal (Disco final)", "gray", (0, 1)),
        (comparacion, "Disco Otsu (amarillo) vs GT (magenta)", None, None),
    ], tamLetra=10)
    return finalizarFigura(figura, ejes)


def crearFiguraResultadoVsGt(roiRgb, gtDiscoRoi, gtCopaRoi, elipseDisco, elipseCopa, mascaraDisco, mascaraCopa):
    """Figura 5: mascaras y elipses finales frente al Ground Truth."""
    comparacion = roiRgb.copy()
    cv2.drawContours(comparacion, contornos(gtDiscoRoi), -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion, contornos(gtCopaRoi), -1, (0, 255, 0), 3)
    dibujarElipse(comparacion, elipseDisco, (255, 255, 0), grosor=3)
    dibujarElipse(comparacion, elipseCopa, (0, 255, 255), grosor=3)

    figura, ejes = plt.subplots(1, 3, figsize=(18, 6), num="5. Hough Elipses vs Ground Truth (ROI)")
    ejes[0].imshow(combinarMascarasVis(gtDiscoRoi, gtCopaRoi), cmap="gray", vmin=0, vmax=255)
    ejes[0].set_title("Ground Truth (Disco gris, Copa blanca)")
    ejes[1].imshow(combinarMascarasVis(mascaraDisco, mascaraCopa), cmap="gray", vmin=0, vmax=255)
    ejes[1].set_title("Hough Elipses (Disco gris, Copa blanca)")
    ejes[2].imshow(comparacion)
    ejes[2].set_title("Comparacion de bordes: Hough Elipses vs GT")
    anadirLeyenda(ejes[2], "Hough Elipse Disco", "Hough Elipse Copa")
    return finalizarFigura(figura, ejes)


# ---------------------------------------------------------------- Figuras de la Variante 1

def crearFiguraCopaOtsu(roiRgb, gtDiscoRoi, gtCopaRoi, disco, copa, tamCierreVasos):
    """Figura 3 (V1): preprocesado de la copa (sin venas ni rampa) y Otsu."""
    comparacion = roiRgb.copy()
    cv2.drawContours(comparacion, contornos(gtDiscoRoi), -1, (255, 0, 255), 3)
    cv2.drawContours(comparacion, contornos(gtCopaRoi), -1, (0, 255, 0), 3)
    cv2.drawContours(comparacion, contornos(disco["disco"], cv2.RETR_LIST), -1, (255, 255, 0), 3)
    cv2.drawContours(comparacion, contornos(copa["copa"], cv2.RETR_LIST), -1, (0, 255, 255), 3)

    # El exterior del disco (NaN) se pinta en negro al dibujar el plano ajustado
    plano = copa["plano_en_disco"]
    mapaRampa = plt.cm.inferno.copy()
    mapaRampa.set_bad(color="black")
    tienePlano = np.any(~np.isnan(plano))
    tituloPlano = "Plano ajustado en disco"
    if tienePlano:
        tituloPlano = (f"Plano ajustado en disco ({float(np.nanmin(plano)):.0f}->{float(np.nanmax(plano)):.0f} | "
                       f"dx={copa['coefs_rampa'][0]:+.2f}/px)")

    figura, ejes = plt.subplots(2, 4, figsize=(20, 9), num="3. Preprocesado anti-sesgo y segmentacion de la Copa")

    # Fila superior: preprocesado del interior del disco
    ejes[0, 0].imshow(copa["canal_base_disco"], cmap="gray")
    ejes[0, 0].set_title("Canal base GB dentro del disco", fontsize=10)
    ejes[0, 1].imshow(copa["sin_vasos_disco"], cmap="gray")
    ejes[0, 1].set_title(f"Cierre en grises (sin venas, {tamCierreVasos}px)", fontsize=10)
    imagenPlano = ejes[0, 2].imshow(plano, cmap=mapaRampa)
    ejes[0, 2].set_title(tituloPlano, fontsize=10)
    if tienePlano:
        barra = figura.colorbar(imagenPlano, ax=ejes[0, 2], fraction=0.046, pad=0.03)
        barra.ax.tick_params(labelsize=8)
    ejes[0, 3].imshow(copa["preparada"], cmap="gray")
    ejes[0, 3].set_title("Sin venas y sin rampa (entrada Otsu)", fontsize=10)

    # Fila inferior: Otsu, limpieza y comparacion con el GT
    ejes[1, 0].imshow(copa["mascara_otsu"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 0].set_title(f"Otsu Copa (umbral={copa['umbral']:.0f})", fontsize=10)
    ejes[1, 1].imshow(copa["apertura"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 1].set_title(f"Apertura ({TAM_APERTURA}px) + limpiarBordes", fontsize=10)
    ejes[1, 2].imshow(copa["copa"], cmap="gray", vmin=0, vmax=1)
    ejes[1, 2].set_title("Envolvente convexa (Convex Hull)", fontsize=10)
    ejes[1, 3].imshow(comparacion)
    ejes[1, 3].set_title("Comparacion Otsu (Disco + Copa) vs GT", fontsize=10)
    anadirLeyenda(ejes[1, 3], "Pred. Disco (Otsu R)", "Pred. Copa (Convex Hull GB)")
    return finalizarFigura(figura, ejes)


def crearFiguraBordesYHough(disco, copa, houghDisco, houghCopa):
    """Figura 4 (V1): contornos, espejo del disco y elipses de Hough de disco y copa."""
    lado = houghDisco["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="
    visBordes, visMitad, visEspejo, visHough = panelesEspejoDisco(houghDisco)

    visBordesCopa = cv2.cvtColor(houghCopa["bordes"] * 255, cv2.COLOR_GRAY2RGB)
    visHoughCopa = visBordesCopa.copy()
    dibujarElipse(visHoughCopa, houghCopa["elipse"], (0, 255, 255), grosor=3)

    figura, ejes = plt.subplots(2, 6, figsize=(23, 8.2), num="4. Mascara inicial, efecto espejo y ajuste Hough")
    mostrarPaneles(ejes, [
        (disco["disco"], "1. Mascara inicial Disco (Otsu)", "gray", (0, 1)),
        (visBordes, "2. Borde completo Disco", None, None),
        (visMitad, f"3. Mitad {lado} (x {condicion} {houghDisco['x_corte']})", None, None),
        (visEspejo, "4. Efecto espejo (guia simetrica)", None, None),
        (visHough, "5. Ajuste Hough (Disco)", None, None),
        (houghDisco["mascara"], "6. Mascara final Hough (Disco)", "gray", (0, 1)),
        (copa["copa"], "1. Mascara inicial Copa", "gray", (0, 1)),
        (visBordesCopa, "2. Borde completo Copa", None, None),
        (visBordesCopa, "3. Borde usado en Copa (sin espejo)", None, None),
        (visBordesCopa, "4. Contorno guia Copa (sin espejo)", None, None),
        (visHoughCopa, "5. Contorno + Hough Elipse (Copa)", None, None),
        (houghCopa["mascara"], "6. Mascara final Hough (Copa)", "gray", (0, 1)),
    ], tamLetra=9.5)
    return finalizarFigura(figura, ejes)


def crearFigurasV1(res, tamCierreVasos):
    """Las 6 figuras de la Variante 1."""
    imgRgb, loc = res["img_rgb"], res["loc"]
    roiRgb = loc["roi_rgb"]
    gtDiscoRoi = recortar(res["gt_disco"], loc["caja_roi"])
    gtCopaRoi = recortar(res["gt_copa"], loc["caja_roi"])
    disco, copa = res["disco"], res["copa"]
    houghDisco, houghCopa = res["hough_disco"], res["hough_copa"]
    metOtsu, metFinal = res["metricas_otsu"], res["metricas_final"]

    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(imgRgb, loc),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(imgRgb, loc, gtDiscoRoi, disco),
        "3_preprocesado_y_segmentacion_copa.png": crearFiguraCopaOtsu(roiRgb, gtDiscoRoi, gtCopaRoi, disco, copa, tamCierreVasos),
        "4_bordes_y_hough.png": crearFiguraBordesYHough(disco, copa, houghDisco, houghCopa),
        "5_hough_vs_gt.png": crearFiguraResultadoVsGt(
            roiRgb, gtDiscoRoi, gtCopaRoi, houghDisco["elipse"], houghCopa["elipse"], houghDisco["mascara"], houghCopa["mascara"],
        ),
        "6_validacion_fronteras.png": figuraValidacionFronteras(
            roiRgb,
            [
                (disco["disco"], gtDiscoRoi, metOtsu["disco"], "Disco - Otsu (Cierre)"),
                (houghDisco["mascara"], gtDiscoRoi, metFinal["disco"], "Disco - Hough Elipses"),
                (copa["copa"], gtCopaRoi, metOtsu["copa"], "Copa - Otsu (Cierre)"),
                (houghCopa["mascara"], gtCopaRoi, metFinal["copa"], "Copa - Hough Elipses"),
            ],
            2, 2, (14, 12), "6. Validacion de fronteras (Error en pixeles)", 0.92, [0.93, 0.15, 0.02, 0.7],
        ),
    }


# ---------------------------------------------------------------- Figuras de la Variante 2

def crearFiguraHoughDiscoV2(disco, houghDisco):
    """Figura 3 (V2): mascara del disco, espejo de la mitad limpia y elipse de Hough."""
    lado = houghDisco["lado_guia"]
    condicion = ">=" if lado == "derecha" else "<="
    visBordes, visMitad, visEspejo, visHough = panelesEspejoDisco(houghDisco)

    figura, ejes = plt.subplots(2, 3, figsize=(16.5, 10), num="3. Disco: mascara inicial, efecto espejo y ajuste Hough")
    mostrarPaneles(ejes, [
        (disco["disco"], "1. Mascara inicial del disco (Otsu + cierre)", "gray", (0, 1)),
        (visBordes, "2. Contorno binario completo (1 px)", None, None),
        (visMitad, f"3. Mitad limpia {lado} (x {condicion} {houghDisco['x_corte']})", None, None),
        (visEspejo, "4. Efecto espejo (guia simetrica reflejada)", None, None),
        (visHough, "5. Ajuste de elipse por Hough sobre guia", None, None),
        (houghDisco["mascara"], "6. Mascara final del disco (Elipse Hough)", "gray", (0, 1)),
    ], tamLetra=10.5)
    return finalizarFigura(figura, ejes)


def crearFiguraPerfilesRadialesCopa(roiRgb, gtCopaRoi, houghDisco, copa, tamCierre1d, zonaRim):
    """Figura 4 (V2): radios muestreados, curvas RGB medianas, perfiles (G+B)/2 y efecto del cierre 1D."""
    perfiles = copa["perfiles"]
    elipseDisco = houghDisco["elipse"]
    ratioMed = copa["ratio_mediana"]
    textoRim = f"{zonaRim[0]:.2f}-{zonaRim[1]:.2f}"

    figura, ejes = plt.subplots(2, 2, figsize=(16, 11), num="4. Deteccion de Copa por Perfiles Radiales RGB (V2)")

    # Panel 1: ROI con los radios y los puntos de corte
    ejeImg = ejes[0, 0]
    imgRadios = roiRgb.copy()
    cv2.drawContours(imgRadios, contornos(gtCopaRoi), -1, (0, 255, 0), 2)
    dibujarElipse(imgRadios, elipseDisco, (255, 255, 0), grosor=2)
    dibujarElipse(imgRadios, copa["elipse_copa"], (0, 255, 255), grosor=3)
    ejeImg.imshow(imgRadios)
    if elipseDisco is not None:
        xc, yc = elipseDisco[0], elipseDisco[1]
        for perfil in perfiles:
            ejeImg.plot([xc, perfil["x_fin"]], [yc, perfil["y_fin"]], color="white", lw=1.0, alpha=0.65)
            ejeImg.scatter([perfil["x_copa"]], [perfil["y_copa"]], c="cyan", s=28, edgecolors="black", linewidths=0.5, zorder=5)
        ejeImg.scatter([xc], [yc], c="yellow", s=90, marker="*", edgecolors="black", zorder=6)
    ejeImg.set_title(f"Radios en mitad {houghDisco['lado_guia']} ({len(perfiles)} radios) | Ratio copa/disco = {ratioMed:.3f}", fontsize=10)
    anadirLeyenda(ejeImg, "Elipse Disco", "Copa Radial RGB")
    ejeImg.axis("off")

    if not perfiles:
        for eje in (ejes[0, 1], ejes[1, 0], ejes[1, 1]):
            eje.axis("off")
        figura.tight_layout()
        return figura

    rNorm = perfiles[0]["r_norm"]

    def prepararEje(eje, titulo, etiquetaY):
        eje.set_title(titulo, fontsize=10)
        eje.set_xlabel("Radio normalizado (r / R_disco)")
        eje.set_ylabel(etiquetaY)
        eje.set_xlim(0.0, 1.0)
        eje.grid(True, alpha=0.3)
        eje.legend(loc="lower left", fontsize=8)

    # Panel 2: mediana de R, G y B a lo largo del radio
    ejeRgb = ejes[0, 1]
    ejeRgb.axvspan(zonaRim[0], zonaRim[1], color="orange", alpha=0.18, label=f"Zona estable del rim ({textoRim})")
    for canal, color in [("R", "red"), ("G", "green"), ("B", "blue")]:
        mediana = np.median([p[f"{canal}_limpio"] for p in perfiles], axis=0)
        ejeRgb.plot(rNorm, mediana, color=color, lw=2.2, label=f"Canal {canal} (sin venas)")
    ejeRgb.axvline(ratioMed, color="darkcyan", ls="--", lw=2.0, label=f"Borde copa detectado ({ratioMed:.2f})")
    prepararEje(ejeRgb, "Patron radial RGB mediano (centro del disco = 0 -> borde = 1)", "Intensidad (0-255)")

    # Panel 3: perfiles (G+B)/2 de cada radio y su mediana
    ejeGb = ejes[1, 0]
    ejeGb.axvspan(zonaRim[0], zonaRim[1], color="orange", alpha=0.18, label="Zona estable del rim")
    for perfil in perfiles:
        ejeGb.plot(rNorm, perfil["GB_limpio"], color="steelblue", lw=1.0, alpha=0.45)
        ejeGb.scatter([perfil["radio_rel"]], [perfil["umbral"]], color="darkcyan", s=18, alpha=0.7)
    ejeGb.plot(rNorm, np.median([p["GB_limpio"] for p in perfiles], axis=0), color="navy", lw=2.5, label="Mediana (G+B)/2")
    ejeGb.axvline(ratioMed, color="darkcyan", ls="--", lw=2.0, label=f"Mediana corte ({ratioMed:.2f})")
    prepararEje(ejeGb, "Perfiles individuales (G+B)/2 y corte desde el rim hacia el centro", "Intensidad (G + B) / 2")

    # Panel 4: efecto del cierre 1D en el radio mas afectado por venas
    ejeVenas = ejes[1, 1]
    masVenas = max(perfiles, key=lambda p: float(np.max(p["G_limpio"] - p["G"])))
    ejeVenas.plot(rNorm, 0.5 * (masVenas["G"] + masVenas["B"]), color="gray", lw=1.5, ls=":", label="Perfil (G+B)/2 original (con venas)")
    ejeVenas.plot(rNorm, masVenas["GB_limpio"], color="teal", lw=2.2, label=f"Tras cierre 1D ({tamCierre1d} muestras)")
    ejeVenas.axhline(masVenas["nivel_rim"], color="orange", ls="--", lw=1.3, label=f"Nivel estable rim ({masVenas['nivel_rim']:.0f})")
    ejeVenas.axhline(masVenas["umbral"], color="crimson", ls="-.", lw=1.3, label=f"Umbral corte ({masVenas['umbral']:.0f})")
    ejeVenas.axvline(masVenas["radio_rel"], color="darkcyan", ls="--", lw=1.8, label=f"Corte en este radio ({masVenas['radio_rel']:.2f})")
    prepararEje(ejeVenas, f"Efecto del cierre 1D y umbral (radio a {masVenas['angulo_deg']:.0f} grados)", "Intensidad (G + B) / 2")

    figura.tight_layout()
    return figura


def crearFigurasV2(res, tamCierre1d, zonaRim):
    """Las 6 figuras de la Variante 2."""
    imgRgb, loc = res["img_rgb"], res["loc"]
    roiRgb = loc["roi_rgb"]
    gtDiscoRoi = recortar(res["gt_disco"], loc["caja_roi"])
    gtCopaRoi = recortar(res["gt_copa"], loc["caja_roi"])
    disco, houghDisco, copa = res["disco"], res["hough_disco"], res["copa"]
    metOtsu, metFinal = res["metricas_otsu"], res["metricas_final"]

    return {
        "1_canales_iluminacion_y_roi.png": crearFiguraCanalesYRoi(imgRgb, loc),
        "2_segmentacion_disco_otsu.png": crearFiguraDiscoOtsu(imgRgb, loc, gtDiscoRoi, disco),
        "3_espejo_y_hough_disco.png": crearFiguraHoughDiscoV2(disco, houghDisco),
        "4_perfiles_radiales_rgb_copa.png": crearFiguraPerfilesRadialesCopa(roiRgb, gtCopaRoi, houghDisco, copa, tamCierre1d, zonaRim),
        "5_resultado_vs_gt.png": crearFiguraResultadoVsGt(
            roiRgb, gtDiscoRoi, gtCopaRoi, houghDisco["elipse"], copa["elipse_copa"], houghDisco["mascara"], copa["mascara_copa"],
        ),
        "6_validacion_fronteras.png": figuraValidacionFronteras(
            roiRgb,
            [
                (disco["disco"], gtDiscoRoi, metOtsu["disco"], "Disco - Otsu (Cierre)"),
                (houghDisco["mascara"], gtDiscoRoi, metFinal["disco"], "Disco - Hough Elipses"),
                (copa["mascara_copa"], gtCopaRoi, metFinal["copa"], "Copa - Perfiles Radiales RGB"),
            ],
            1, 3, (19, 6), "6. Validacion de fronteras (V2 - Error en pixeles)", 0.93, [0.94, 0.15, 0.015, 0.7],
        ),
    }


# ---------------------------------------------------------------- Figuras de evaluacion (evaluar.py)

def crearFiguraCurvaRoc(curvasPorLote, titulo):
    """Curva ROC de uno o varios lotes marcando el punto de corte elegido."""
    figura, eje = plt.subplots(figsize=(8.2, 6.5), num=titulo)
    eje.plot([0.0, 1.0], [0.0, 1.0], color="gray", ls="--", lw=1.4, label="Azar (ROC-AUC = 0.500)")

    paleta = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for idx, item in enumerate(curvasPorLote):
        color = paleta[idx % len(paleta)]
        roc, clas, nombre = item["roc"], item["clasificacion"], item["nombre"]
        eje.plot(roc["fpr"], roc["tpr"], color=color, lw=2.4, label=f"{nombre} (ROC-AUC = {roc['auc']:.3f})")

        # Punto de la curva que corresponde al umbral de CDR usado
        if not np.isnan(clas["sensibilidad"]) and not np.isnan(clas["especificidad"]):
            fprOp, tprOp = 1.0 - clas["especificidad"], clas["sensibilidad"]
            eje.scatter(
                [fprOp], [tprOp], color=color, s=85, zorder=6, edgecolors="black", linewidths=1.1,
                label=(f"  Punto {nombre} (CDR >= {clas['umbral_cdr']:.3f}: "
                       f"Sens={100 * tprOp:.1f}%, Esp={100 * clas['especificidad']:.1f}%)"),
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


def crearFiguraMatrizConfusion(lotesClasificacion, titulo):
    """Matriz de confusion de cada lote con conteos y porcentajes (sobre su clase y sobre el total)."""
    numLotes = len(lotesClasificacion)
    figura, ejes = plt.subplots(1, numLotes, figsize=(6.2 * numLotes + 0.8, 5.6), num=titulo)
    ejes = np.atleast_1d(ejes)

    def porcentaje(parte, total):
        return (100.0 * parte / total) if total > 0 else np.nan

    for eje, item in zip(ejes, lotesClasificacion):
        clas, roc, nombre = item["clasificacion"], item["roc"], item["nombre"]
        nNormal, nGlaucoma, nTotal = clas["n_normal"], clas["n_glaucoma"], clas["n_total"]

        # Filas: clase real [Ojo sano, Glaucoma]; columnas: prediccion [Ojo sano, Glaucoma]
        celdas = [
            [("VN", clas["vn"], nNormal), ("FP", clas["fp"], nNormal)],
            [("FN", clas["fn"], nGlaucoma), ("VP", clas["vp"], nGlaucoma)],
        ]
        matrizPct = np.array([[porcentaje(conteo, nClase) for _, conteo, nClase in fila] for fila in celdas], dtype=np.float64)

        eje.imshow(matrizPct, cmap="Blues", vmin=0.0, vmax=100.0)
        for f in range(2):
            for c in range(2):
                sigla, conteo, nClase = celdas[f][c]
                texto = f"{sigla}: {conteo}\n({porcentaje(conteo, nClase):.1f}% clase)\n[{porcentaje(conteo, nTotal):.1f}% total]"
                eje.text(c, f, texto, ha="center", va="center", fontsize=10.5, fontweight="bold",
                         color="white" if matrizPct[f, c] >= 55.0 else "#1a1a1a")

        eje.set_xticks([0, 1])
        eje.set_xticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_yticks([0, 1])
        eje.set_yticklabels(["Ojo sano", "Glaucoma"], fontsize=10.5)
        eje.set_xlabel("Prediccion del sistema", fontsize=10.5, fontweight="bold")
        eje.set_ylabel("Etiqueta real (GT)", fontsize=10.5, fontweight="bold")

        aucTxt = f" | AUC={roc['auc']:.3f}" if not np.isnan(roc["auc"]) else ""
        eje.set_title(
            f"{nombre} (CDR >= {clas['umbral_cdr']:.3f})\n"
            f"Exact.={100 * clas['exactitud']:.1f}% | Sens.={100 * clas['sensibilidad']:.1f}% | "
            f"Esp.={100 * clas['especificidad']:.1f}%{aucTxt}",
            fontsize=10,
        )

    figura.suptitle(titulo, fontsize=12.5, fontweight="bold", y=1.01)
    figura.tight_layout()
    return figura
