import argparse
import csv
import json
import os

import numpy as np
import matplotlib.pyplot as plt

import main_v1 as v1
import main_v2 as v2
from auxiliares import CARPETA_SALIDA, TOLERANCIA_FRONTERA_PX, cargarEtiquetasIndice
from metricas import calcularCurvaRoc, clasificarGlaucomaCdr, elegirUmbralYouden, evaluarClasificacionBinaria
from visualizacion import crearFiguraCurvaRoc, crearFiguraMatrizConfusion


RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"
METRICAS_CSV = ("dice", "iou", "precision", "sensibilidad", "assd_px", "hd_px", "hd95_px", "bf_score")


def filaCsv(idImagen, res, infoIndice):
    """Fila plana del CSV con las metricas de una imagen (columnas 'otsu' = mascara de Otsu, 'hough' = resultado final)."""
    fila = {
        "imagen": idImagen,
        "etiqueta_gt": infoIndice["label"] if infoIndice is not None else np.nan,
        "clase_gt": ("Glaucoma" if infoIndice["label"] == 1 else "Ojo sano") if infoIndice is not None else "Desconocida",
        "loc_error_px": res["metricas_loc"]["error_centroide_px"],
        "loc_cobertura_roi": res["metricas_loc"]["cobertura_disco_roi"],
        "loc_disco_completo": int(res["metricas_loc"]["disco_completo_en_roi"]),
        "cdr_gt": res["metricas_final"]["cdr"]["cdr_gt"],
    }
    for metodo, metricas in (("otsu", res["metricas_otsu"]), ("hough", res["metricas_final"])):
        for estructura in ("disco", "copa"):
            for clave in METRICAS_CSV:
                fila[f"{metodo}_{estructura}_{clave}"] = metricas[estructura][clave]
        fila[f"{metodo}_cdr_pred"] = metricas["cdr"]["cdr_pred"]
        fila[f"{metodo}_cdr_error"] = metricas["cdr"]["error_cdr"]
        fila[f"{metodo}_cdr_abs_error"] = metricas["cdr"]["error_abs_cdr"]
    return fila


def anotarClasificacion(filas, umbralCdr):
    """Anade a cada fila la prediccion (Ojo sano / Glaucoma) y si es VP, VN, FP o FN."""
    for fila in filas:
        etiquetaPred, clasePred = clasificarGlaucomaCdr(fila["hough_cdr_pred"], umbralCdr)
        fila["umbral_cdr"] = umbralCdr
        fila["etiqueta_pred"] = etiquetaPred if etiquetaPred is not None else np.nan
        fila["clase_pred"] = clasePred

        gt = fila["etiqueta_gt"]
        if etiquetaPred is None or (isinstance(gt, float) and np.isnan(gt)):
            fila["resultado_clasificacion"] = "N/A"
        elif int(gt) == 1:
            fila["resultado_clasificacion"] = "VP" if etiquetaPred == 1 else "FN"
        else:
            fila["resultado_clasificacion"] = "FP" if etiquetaPred == 1 else "VN"


def resumirColumna(filas, clave):
    """Media, desviacion tipica y mediana de una columna ignorando los NaN."""
    valores = np.array([fila[clave] for fila in filas], dtype=np.float64)
    validos = valores[~np.isnan(valores)]
    if validos.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(validos)), float(np.std(validos)), float(np.median(validos))


def imprimirResumenLote(filas, nombreLote, version, toleranciaPx, clasificacion, roc):
    """Resumen por consola de localizacion, segmentacion, CDR, peores casos y clasificacion."""
    total = len(filas)
    completos = sum(fila["loc_disco_completo"] for fila in filas)
    errMedia, errDesv, errMed = resumirColumna(filas, "loc_error_px")

    print(f"\n=== {version.upper()} - lote '{nombreLote}' ({total} imagenes) ===")
    print(f"Localizacion: discos 100 % en ROI = {completos}/{total} ({100 * completos / total:.1f} %) | "
          f"error centroide = {errMedia:.1f} +- {errDesv:.1f} px (mediana {errMed:.1f} px)")

    print("Segmentacion (media +- desviacion (mediana)):")
    nombreCopa = "Perfiles radiales" if version == "v2" else "Hough"
    filasSeg = [("disco", "otsu", "Disco - Otsu"), ("disco", "hough", "Disco - Hough"), ("copa", "hough", f"Copa - {nombreCopa}")]
    if version == "v1":
        filasSeg.insert(2, ("copa", "otsu", "Copa - Otsu + Convex Hull"))
    for estructura, metodo, nombre in filasSeg:
        partes = []
        for clave, etiqueta, decimales in [("dice", "Dice", 3), ("iou", "IoU", 3), ("assd_px", "ASSD", 1),
                                           ("hd95_px", "HD95", 1), ("hd_px", "HD", 1), ("bf_score", f"BF@{toleranciaPx:.0f}px", 3)]:
            media, desv, mediana = resumirColumna(filas, f"{metodo}_{estructura}_{clave}")
            partes.append(f"{etiqueta}={media:.{decimales}f}+-{desv:.{decimales}f} ({mediana:.{decimales}f})")
        print(f"  {nombre:<26}: " + " | ".join(partes))

    maeMedia, maeDesv, maeMed = resumirColumna(filas, "hough_cdr_abs_error")
    sesgo, _, _ = resumirColumna(filas, "hough_cdr_error")
    cdrGt = np.array([fila["cdr_gt"] for fila in filas], dtype=np.float64)
    cdrPred = np.array([fila["hough_cdr_pred"] for fila in filas], dtype=np.float64)
    validos = ~np.isnan(cdrGt) & ~np.isnan(cdrPred)
    corrR = float(np.corrcoef(cdrGt[validos], cdrPred[validos])[0, 1]) if np.sum(validos) > 1 else np.nan
    print(f"CDR: MAE = {maeMedia:.4f} +- {maeDesv:.4f} (mediana {maeMed:.4f}) | sesgo = {sesgo:+.4f} | r de Pearson = {corrR:.3f}")

    print("5 peores imagenes por ASSD:")
    for estructura in ("disco", "copa"):
        claveAssd = f"hough_{estructura}_assd_px"
        peores = sorted(filas, key=lambda f: np.inf if np.isnan(f[claveAssd]) else f[claveAssd], reverse=True)[:5]
        for fila in peores:
            print(f"  {estructura:<5} {fila['imagen']}: Dice = {fila[f'hough_{estructura}_dice']:.3f} | "
                  f"ASSD = {fila[claveAssd]:.1f} px | HD95 = {fila[f'hough_{estructura}_hd95_px']:.1f} px")

    if clasificacion is None:
        return
    c = clasificacion
    print(f"Clasificacion con CDR >= {c['umbral_cdr']:.4f}: ROC-AUC = {roc['auc']:.3f} | "
          f"exactitud = {100 * c['exactitud']:.1f} % ({c['vp'] + c['vn']}/{c['n_total']}) | "
          f"sensibilidad = {100 * c['sensibilidad']:.1f} % | especificidad = {100 * c['especificidad']:.1f} % | "
          f"J = {c['youden_j']:.3f}")
    print(f"  VP = {c['vp']} | FN = {c['fn']} | VN = {c['vn']} | FP = {c['fp']}")
    for fila in filas:
        print(f"  {fila['imagen']}: real = {fila['clase_gt']:<8} | CDR GT = {fila['cdr_gt']:.3f} | "
              f"CDR pred = {fila['hough_cdr_pred']:.3f} | prediccion = {fila['clase_pred']:<8} | {fila['resultado_clasificacion']}")


def evaluarLote(nombreLote, idsImagenes, etiquetasIndice, version, espejo, toleranciaPx, umbralCdr):
    """Evalua un lote; si umbralCdr es None se calibra con el indice de Youden sobre el propio lote."""
    variante = v1 if version == "v1" else v2
    filas = []
    for indice, idImagen in enumerate(idsImagenes, start=1):
        res = variante.procesarImagen(os.path.join(RUTA_IMAGENES, f"{idImagen}.jpg"), espejo=espejo, toleranciaPx=toleranciaPx)
        fila = filaCsv(idImagen, res, etiquetasIndice.get(idImagen))
        filas.append(fila)
        print(f"[{nombreLote.upper()} {indice:02d}/{len(idsImagenes)}] {idImagen} | "
              f"Disco Dice={fila['hough_disco_dice']:.3f} | Copa Dice={fila['hough_copa_dice']:.3f} | "
              f"CDR={fila['hough_cdr_pred']:.3f} (GT={fila['cdr_gt']:.3f})")

    clasificacion, roc = None, None
    validas = [f for f in filas if not (isinstance(f["etiqueta_gt"], float) and np.isnan(f["etiqueta_gt"]))]
    if validas:
        yTrue = [int(f["etiqueta_gt"]) for f in validas]
        scores = [float(f["hough_cdr_pred"]) for f in validas]
        if umbralCdr is None:
            umbralCdr = elegirUmbralYouden(yTrue, scores)["umbral_cdr"]
        anotarClasificacion(filas, umbralCdr)
        clasificacion = evaluarClasificacionBinaria(yTrue, scores, umbralCdr)
        roc = calcularCurvaRoc(yTrue, scores)

    imprimirResumenLote(filas, nombreLote, version, toleranciaPx, clasificacion, roc)
    return {"nombre": nombreLote, "filas": filas, "clasificacion": clasificacion, "roc": roc}


def guardarCsv(filas, rutaCsv):
    os.makedirs(os.path.dirname(rutaCsv), exist_ok=True)
    with open(rutaCsv, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nResultados por imagen guardados en: {rutaCsv}")


def main():
    parser = argparse.ArgumentParser(description="Evaluacion cuantitativa y curva ROC sobre split.json")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Variante a evaluar")
    parser.add_argument("--split", choices=["dev", "test", "ambos"], default="dev", help="Lote a evaluar")
    parser.add_argument("--umbral-cdr", type=float, default=None, help="Umbral de CDR fijo para clasificar glaucoma")
    parser.add_argument("--mirror", action="store_true", help="Reflejar horizontalmente las imagenes")
    parser.add_argument("--tol", type=float, default=TOLERANCIA_FRONTERA_PX, help="Tolerancia en pixeles del BF-score")
    parser.add_argument("--no-mostrar", action="store_true", help="Guardar las graficas sin abrir ventanas")
    argumentos = parser.parse_args()

    with open(RUTA_SPLIT, encoding="utf-8") as archivo:
        splits = json.load(archivo)
    etiquetasIndice = cargarEtiquetasIndice()
    variante = v1 if argumentos.version == "v1" else v2
    etiqueta = variante.ETIQUETA_METODO + ("_mirror" if argumentos.mirror else "")

    # El umbral se calibra con Youden en dev y se congela para test.
    # Si solo se evalua test, se usa el umbral ya calibrado en dev guardado en la variante.
    umbral = argumentos.umbral_cdr
    resultados = []
    for nombreLote in (["dev", "test"] if argumentos.split == "ambos" else [argumentos.split]):
        if nombreLote == "test" and umbral is None:
            umbral = variante.UMBRAL_CDR_GLAUCOMA
        resultado = evaluarLote(nombreLote, splits[nombreLote], etiquetasIndice, argumentos.version,
                                argumentos.mirror, argumentos.tol, umbral)
        if nombreLote == "dev" and umbral is None and resultado["clasificacion"] is not None:
            umbral = resultado["clasificacion"]["umbral_cdr"]
        resultados.append(resultado)
        guardarCsv(resultado["filas"], os.path.join(CARPETA_SALIDA, f"metricas_{nombreLote}_{etiqueta}.csv"))

    # Curva ROC y matriz de confusion
    curvas = [{"nombre": f"{r['nombre']} (n={len(r['filas'])})", "roc": r["roc"], "clasificacion": r["clasificacion"]}
              for r in resultados if r["roc"] is not None]
    if not curvas:
        return
    etiquetaSplit = "dev_y_test" if argumentos.split == "ambos" else argumentos.split
    figRoc = crearFiguraCurvaRoc(curvas, titulo=f"Curva ROC ({argumentos.version.upper()}) - Lote: {argumentos.split}")
    rutaRoc = os.path.join(CARPETA_SALIDA, f"roc_{etiquetaSplit}_{etiqueta}.png")
    figRoc.savefig(rutaRoc, dpi=150, bbox_inches="tight")
    print(f"Curva ROC guardada en: {rutaRoc}")

    figCm = crearFiguraMatrizConfusion(curvas, titulo=f"Matriz de Confusion ({argumentos.version.upper()}) - Lote: {argumentos.split}")
    rutaCm = os.path.join(CARPETA_SALIDA, f"matriz_confusion_{etiquetaSplit}_{etiqueta}.png")
    figCm.savefig(rutaCm, dpi=150, bbox_inches="tight")
    print(f"Matriz de confusion guardada en: {rutaCm}")

    if argumentos.no_mostrar:
        plt.close(figRoc)
        plt.close(figCm)
    else:
        plt.show()


if __name__ == "__main__":
    main()
