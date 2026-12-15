import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from auxiliares import cargarImagenYgt
import main_v1 as v1
import main_v2 as v2
from metricas import evaluarCdr, metricasRegion
from visualizacion import crearFiguraHoughVsGt


# Configuracion rapida (tambien puedes pasar valores por terminal)
PERCENTILES = [88, 90, 92, 95, None]  # None = sin techo (Otsu original)
IMAGENES = None                       # None = todas las de dev; o ej. ["g0004", "g0017", "n0196"]
VERSION = "v2"                        # "v2" (Perfiles RGB) o "v1" (Convex Hull)
CARPETA_SALIDA = "comparacion_percentiles"

RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"


'''Formatea el nombre del archivo para que el visor ordene cada imagen y sus percentiles juntos.'''
def nombreArchivoSalida(idImagen, percentil):
    if percentil is None or percentil >= 100:
        return f"{idImagen}_p100_sin_techo.png"
    return f"{idImagen}_p{int(percentil):03d}.png"


'''Genera solo la figura de comparacion con GT para una imagen y todos los percentiles pedidos.'''
def procesarImagenPercentiles(idImagen, percentiles, version, carpetaSalida):
    rutaImg = os.path.join(RUTA_IMAGENES, f"{idImagen}.jpg")
    _, imgRgb, gtDisco, gtCopa = cargarImagenYgt(rutaImg, v2.CARPETA_MASCARAS, espejo=False)

    # Paso 1 (el mas lento): se calcula una sola vez por imagen y se reutiliza en todos los percentiles
    loc = v2.localizarYrecortarRoi(
        imgRgb, gtDisco, gtCopa, v2.SIGMA_GAUSS, v2.TAM_ROI, v2.SIGMA_FONDO, v2.UMBRAL_FOV,
    )
    usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)

    for pct in percentiles:
        pctReal = None if (pct is None or pct >= 100) else float(pct)

        if version == "v1":
            otsu = v1.segmentarOtsuDosEtapas(
                loc["roi_r"], loc["roi_g"], loc["roi_b"], v1.TAM_APERTURA, v1.TAM_CIERRE,
                centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
                canalCopa=v1.CANAL_COPA, tamCierreVasos=v1.TAM_CIERRE_VASOS,
                percentilTechoDisco=pctReal,
            )
            hough = v1.ajustarHough(
                otsu["cierre_r"], otsu["cierre_g"],
                usarMitadDerecha=usarMitadDerecha, sigmaCentroCopa=v1.SIGMA_CENTRO_COPA,
            )
            umbralR = otsu["umbral_r"]
            houghVis = hough
        else:
            otsuDisco, houghDisco = v2.segmentarYajustarDisco(
                loc["roi_r"], v2.TAM_APERTURA, v2.TAM_CIERRE,
                centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
                usarMitadDerecha=usarMitadDerecha, percentilTechoDisco=pctReal,
            )
            copaRadial = v2.detectarCopaV2(
                loc["roi_rgb"], houghDisco, usarMitadDerecha=usarMitadDerecha,
                numRadios=v2.NUM_RADIOS_COPA, anguloMax=v2.ANGULO_MAX_RADIOS,
                tamCierre1d=v2.TAM_CIERRE_1D_RADIO, fraccionSalto=v2.FRACCION_SALTO_RIM,
            )
            umbralR = otsuDisco["umbral_r"]
            houghVis = {
                "elipse_disco": houghDisco["elipse_disco"],
                "elipse_copa": copaRadial["elipse_copa"],
                "mascara_elip_r": houghDisco["mascara_elip_r"],
                "mascara_elip_g": copaRadial["mascara_copa"],
            }

        # Metricas rapidas en la ROI para imprimirlas directamente en la cabecera de la imagen
        diceDisco = metricasRegion(houghVis["mascara_elip_r"], loc["roi_gt_disco"])["dice"]
        diceCopa = metricasRegion(houghVis["mascara_elip_g"], loc["roi_gt_copa"])["dice"]
        cdr = evaluarCdr(houghVis["mascara_elip_r"], houghVis["mascara_elip_g"], loc["roi_gt_disco"], loc["roi_gt_copa"])

        etqPct = "Sin techo (Otsu base)" if pctReal is None else f"Techo P{pctReal:.0f}"
        fig = crearFiguraHoughVsGt(loc, houghVis)
        fig.subplots_adjust(top=0.86)
        fig.suptitle(
            f"{idImagen} ({version.upper()}) | {etqPct} (umbral R={umbralR:.0f}) | "
            f"Disco Dice={diceDisco:.3f} | Copa Dice={diceCopa:.3f} | "
            f"CDR={cdr['cdr_pred']:.3f} (GT {cdr['cdr_gt']:.3f})",
            fontsize=12, fontweight="bold", y=0.97,
        )

        rutaSalida = os.path.join(carpetaSalida, nombreArchivoSalida(idImagen, pctReal))
        fig.savefig(rutaSalida, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  {os.path.basename(rutaSalida):<28} -> Disco={diceDisco:.3f} | Copa={diceCopa:.3f} | CDR={cdr['cdr_pred']:.3f} (GT {cdr['cdr_gt']:.3f})")


'''Parsea una lista de percentiles aceptando numeros o 'none'/'sin'.'''
def parsearPercentiles(listaTxt):
    salida = []
    for txt in listaTxt:
        t = txt.strip().lower()
        if t in ("none", "sin", "base", "100"):
            salida.append(None)
        else:
            salida.append(float(t))
    return salida


def main():
    parser = argparse.ArgumentParser(description="Compara distintos percentiles techo de Otsu guardando solo la figura 5.")
    parser.add_argument("--percentiles", nargs="+", default=None, help="Lista de percentiles (ej. 88 90 92 95 none)")
    parser.add_argument("--imagenes", nargs="+", default=None, help="IDs concretos (ej. g0004 g0017 n0196). Por defecto: todo dev")
    parser.add_argument("--version", choices=["v1", "v2"], default=VERSION, help="Version del flujo (por defecto: v2)")
    parser.add_argument("--carpeta", default=CARPETA_SALIDA, help="Carpeta unica donde guardar todas las imagenes")
    args = parser.parse_args()

    percentiles = parsearPercentiles(args.percentiles) if args.percentiles else PERCENTILES
    if args.imagenes:
        ids = args.imagenes
    elif IMAGENES is not None:
        ids = IMAGENES
    else:
        with open(RUTA_SPLIT, encoding="utf-8") as archivo:
            ids = json.load(archivo)["dev"]

    os.makedirs(args.carpeta, exist_ok=True)
    print(f"Generando comparativa en '{args.carpeta}/' ({len(ids)} imagenes x {len(percentiles)} percentiles, {args.version})...")
    for idx, idImg in enumerate(ids, start=1):
        print(f"[{idx:02d}/{len(ids)}] {idImg}")
        procesarImagenPercentiles(idImg, percentiles, args.version, args.carpeta)
    print(f"\nListo. Abre '{args.carpeta}/' en tu visor de imagenes para comparar con las flechas.")


if __name__ == "__main__":
    main()
