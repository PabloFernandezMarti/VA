import argparse
import json
import os
import cv2
import numpy as np
from matplotlib.lines import Line2D

from auxiliares import cargarImagenYgt, dibujarElipse
import main_v1 as v1
import main_v2 as v2
from metricas import evaluarCdr, metricasRegion


# Configuracion rapida (tambien se puede pasar por terminal con --percentil)
PERCENTIL_TECHO_DISCO = "auto"  # "auto" = elegido por imagen (solo v2), numero fijo (ej. 90) o None = sin techo
VERSION = "v2"              # "v2" (Perfiles RGB) o "v1" (Convex Hull)
GROSOR_CONTORNO = 5         # Grosor de contornos/elipses para verse bien en el mosaico

RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"


'''Interpreta el argumento de percentil aceptando numeros o "none"/"sin".'''
def parsearPercentil(valor):
    if valor is None:
        return None
    txt = str(valor).strip().lower()
    if txt in ("none", "sin", "base", "100"):
        return None
    if txt == "auto":
        return "auto"
    return float(txt)


'''Texto corto del percentil para titulos y mensajes.'''
def etiquetaPercentil(percentilTecho):
    if percentilTecho == "auto":
        return "Techo automatico (P80-P96)"
    if percentilTecho is None:
        return "Sin techo (Otsu base)"
    return f"Techo P{percentilTecho:.0f}"


'''Ejecuta el flujo en una imagen y devuelve la ROI con elipses reales y predichas.'''
def generarPanelImagen(idImagen, percentilTecho, version):
    rutaImg = os.path.join(RUTA_IMAGENES, f"{idImagen}.jpg")
    _, imgRgb, gtDisco, gtCopa = cargarImagenYgt(rutaImg, v2.CARPETA_MASCARAS, espejo=False)

    loc = v2.localizarYrecortarRoi(
        imgRgb, gtDisco, gtCopa, v2.SIGMA_GAUSS, v2.TAM_ROI, v2.SIGMA_FONDO, v2.UMBRAL_FOV,
    )
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)

    if version == "v1":
        otsu = v1.segmentarOtsuDosEtapas(
            loc["roi_r"], loc["roi_g"], loc["roi_b"], v1.TAM_APERTURA, v1.TAM_CIERRE,
            centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
            canalCopa=v1.CANAL_COPA, tamCierreVasos=v1.TAM_CIERRE_VASOS,
            percentilTechoDisco=percentilTecho,
        )
        hough = v1.ajustarHough(
            otsu["cierre_r"], otsu["cierre_g"],
            usarMitadDerecha=usarMitadDerecha, sigmaCentroCopa=v1.SIGMA_CENTRO_COPA,
        )
        elipseDisco = hough["elipse_disco"]
        elipseCopa = hough["elipse_copa"]
        mascaraDisco = hough["mascara_elip_r"]
        mascaraCopa = hough["mascara_elip_g"]
        percentilUsado = percentilTecho
    else:
        if percentilTecho == "auto":
            otsuDisco, houghDisco = v2.segmentarDiscoPercentilAuto(
                loc["roi_r"], centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
                usarMitadDerecha=usarMitadDerecha,
            )
        else:
            otsuDisco, houghDisco = v2.segmentarYajustarDisco(
                loc["roi_r"], v2.TAM_APERTURA, v2.TAM_CIERRE,
                centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
                usarMitadDerecha=usarMitadDerecha, percentilTechoDisco=percentilTecho,
            )
        percentilUsado = otsuDisco["percentil"]
        copaRadial = v2.detectarCopaV2(
            loc["roi_rgb"], houghDisco, usarMitadDerecha=usarMitadDerecha,
            numRadios=v2.NUM_RADIOS_COPA, anguloMax=v2.ANGULO_MAX_RADIOS,
            tamCierre1d=v2.TAM_CIERRE_1D_RADIO, fraccionSalto=v2.FRACCION_SALTO_RIM,
        )
        elipseDisco = houghDisco["elipse_disco"]
        elipseCopa = copaRadial["elipse_copa"]
        mascaraDisco = houghDisco["mascara_elip_r"]
        mascaraCopa = copaRadial["mascara_copa"]

    # Construimos la imagen de etapa 5: ROI RGB con bordes GT y elipses predichas
    contornosGtDisco, _ = cv2.findContours(loc["roi_gt_disco"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornosGtCopa, _ = cv2.findContours(loc["roi_gt_copa"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    panelRgb = loc["roi_rgb"].copy()
    cv2.drawContours(panelRgb, contornosGtDisco, -1, (255, 0, 255), GROSOR_CONTORNO)
    cv2.drawContours(panelRgb, contornosGtCopa, -1, (0, 255, 0), GROSOR_CONTORNO)
    dibujarElipse(panelRgb, elipseDisco, (255, 255, 0), grosor=GROSOR_CONTORNO)
    dibujarElipse(panelRgb, elipseCopa, (0, 255, 255), grosor=GROSOR_CONTORNO)

    diceDisco = metricasRegion(mascaraDisco, loc["roi_gt_disco"])["dice"]
    diceCopa = metricasRegion(mascaraCopa, loc["roi_gt_copa"])["dice"]
    cdr = evaluarCdr(mascaraDisco, mascaraCopa, loc["roi_gt_disco"], loc["roi_gt_copa"])

    return {
        "id": idImagen,
        "imagen": panelRgb,
        "dice_disco": diceDisco,
        "dice_copa": diceCopa,
        "error_cdr": cdr["error_abs_cdr"],
        "percentil": percentilUsado,
    }


'''Dibuja las 40 imagenes de dev en una unica ventana (4 filas x 10 columnas).'''
def crearVentanaMosaico(resultados, percentilTecho, version, plt):
    filas, columnas = 4, 10
    etqPct = etiquetaPercentil(percentilTecho)

    figura, ejes = plt.subplots(
        filas, columnas, figsize=(21, 9.8),
        num=f"Mosaico dev (40 ojos) - {version.upper()} | {etqPct}",
    )

    for eje, res in zip(ejes.ravel(), resultados):
        eje.imshow(res["imagen"])
        # Resaltamos en rojo si el disco queda por debajo de 0.80 de Dice
        colorTitulo = "#c62828" if res["dice_disco"] < 0.80 else "#111111"
        # En modo automatico indicamos el percentil elegido para cada imagen
        etqImg = f"{res['id']} P{res['percentil']}" if percentilTecho == "auto" else res["id"]
        eje.set_title(
            f"{etqImg}  (D:{res['dice_disco']:.2f} C:{res['dice_copa']:.2f})",
            fontsize=8.5, fontweight="bold" if res["dice_disco"] < 0.80 else "normal",
            color=colorTitulo, pad=3,
        )
        eje.axis("off")

    for eje in ejes.ravel()[len(resultados):]:
        eje.axis("off")

    mediaDisco = float(np.mean([r["dice_disco"] for r in resultados]))
    mediaCopa = float(np.mean([r["dice_copa"] for r in resultados]))
    maeCdr = float(np.nanmean([r["error_cdr"] for r in resultados]))

    figura.suptitle(
        f"Etapa 5 - ROI vs Ground Truth en dev (40 ojos: 2 filas Glaucoma + 2 filas Sanos) | "
        f"{version.upper()} | {etqPct}\n"
        f"Media Disco Dice = {mediaDisco:.3f}  |  Media Copa Dice = {mediaCopa:.3f}  |  "
        f"MAE CDR = {maeCdr:.4f}  (en rojo: Disco < 0.80)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    leyenda = [
        Line2D([0], [0], color=(1, 1, 0), lw=3, label="Pred. Disco (amarillo)"),
        Line2D([0], [0], color=(0, 1, 1), lw=3, label="Pred. Copa (cian)"),
        Line2D([0], [0], color=(1, 0, 1), lw=3, label="Ref. GT Disco (magenta)"),
        Line2D([0], [0], color=(0, 1, 0), lw=3, label="Ref. GT Copa (verde)"),
    ]
    figura.legend(
        handles=leyenda, loc="upper center", bbox_to_anchor=(0.5, 0.922),
        ncol=4, frameon=True, facecolor="#222222", edgecolor="#555555",
        labelcolor="white", fontsize=9.5,
    )

    figura.subplots_adjust(left=0.01, right=0.99, top=0.865, bottom=0.015, wspace=0.06, hspace=0.22)
    return figura


def main():
    parser = argparse.ArgumentParser(
        description="Muestra en una misma ventana la etapa 5 (ROI con elipses reales y predichas) de las 40 imagenes de dev.",
    )
    parser.add_argument(
        "-p", "--percentil", default=PERCENTIL_TECHO_DISCO,
        help="Percentil techo para Otsu del disco: 'auto' (por imagen, solo v2), un numero fijo (ej. 90) o 'none' para sin techo",
    )
    parser.add_argument(
        "--version", choices=["v1", "v2"], default=VERSION,
        help="Version del algoritmo (por defecto: v2)",
    )
    parser.add_argument(
        "--guardar", default=None,
        help="Ruta opcional para guardar el mosaico como imagen PNG (ej. mosaico_p92.png)",
    )
    parser.add_argument(
        "--no-mostrar", action="store_true",
        help="No abre la ventana interactiva (util junto con --guardar)",
    )
    args = parser.parse_args()

    import matplotlib
    if args.no_mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    percentilTecho = parsearPercentil(args.percentil)
    if percentilTecho == "auto" and args.version == "v1":
        parser.error("el percentil 'auto' solo esta implementado en v2; usa un percentil fijo con --version v1")

    with open(RUTA_SPLIT, "r", encoding="utf-8") as archivo:
        idsDev = json.load(archivo)["dev"]

    print(f"Procesando {len(idsDev)} imagenes de dev ({args.version.upper()}, {etiquetaPercentil(percentilTecho)})...")

    resultados = []
    for indice, idImagen in enumerate(idsDev, 1):
        res = generarPanelImagen(idImagen, percentilTecho, args.version)
        resultados.append(res)
        etqP = "sin techo" if res["percentil"] is None else f"P{res['percentil']:g}"
        print(
            f"  [{indice:2d}/{len(idsDev)}] {idImagen} ({etqP}) -> "
            f"Disco={res['dice_disco']:.3f} | Copa={res['dice_copa']:.3f} | "
            f"ErrCDR={res['error_cdr']:.3f}"
        )

    figura = crearVentanaMosaico(resultados, percentilTecho, args.version, plt)

    if args.guardar:
        carpeta = os.path.dirname(args.guardar)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)
        figura.savefig(args.guardar, dpi=150)
        print(f"Mosaico guardado en: {args.guardar}")

    if not args.no_mostrar:
        plt.show()
    else:
        plt.close(figura)


if __name__ == "__main__":
    main()
