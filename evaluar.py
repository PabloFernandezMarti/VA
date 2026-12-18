import argparse
import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt

from auxiliares import cargarEtiquetasIndice, cargarImagenYgt
import main_v1 as v1
import main_v2 as v2
from metricas import (
    calcularCurvaRoc,
    clasificarGlaucomaCdr,
    elegirUmbralYouden,
    evaluarClasificacionBinaria,
    evaluarLocalizacion,
    evaluarSegmentacion,
)
from visualizacion import (
    crearFiguraCurvaRoc,
    crearFiguraMatrizConfusion,
    imprimirSeccion,
    imprimirTabla,
)



RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"
RUTA_INDEX = "./VA_P2_Public_Dataset/index.json"



'''Ejecuta la variante elegida (v1 o v2) sobre una imagen y devuelve sus metricas.'''
def evaluarImagen(idImagen, version="v1", espejo=False, toleranciaPx=v1.TOLERANCIA_FRONTERA_PX):
    rutaImg = os.path.join(RUTA_IMAGENES, f"{idImagen}.jpg")
    _, imgRgb, gtDisco, gtCopa = cargarImagenYgt(rutaImg, v1.CARPETA_MASCARAS, espejo=espejo)

    if version == "v1":
        loc = v1.localizarYrecortarRoi(
            imgRgb, gtDisco, gtCopa, v1.SIGMA_GAUSS, v1.TAM_ROI, v1.SIGMA_FONDO, v1.UMBRAL_FOV,
        )
        otsu = v1.segmentarOtsuDosEtapas(
            loc["roi_r"], loc["roi_g"], loc["roi_b"], v1.TAM_APERTURA, v1.TAM_CIERRE,
            centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
            canalCopa=v1.CANAL_COPA, tamCierreVasos=v1.TAM_CIERRE_VASOS,
        )
        usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)
        hough = v1.ajustarHough(
            otsu["cierre_r"], otsu["cierre_g"],
            usarMitadDerecha=usarMitadDerecha,
            sigmaCentroCopa=v1.SIGMA_CENTRO_COPA,
        )
        metricasLoc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gtDisco)
        metricasOtsu = evaluarSegmentacion(
            otsu["cierre_r"], otsu["cierre_g"], gtDisco, gtCopa,
            cajaRoi=loc["caja_roi"], toleranciaPx=toleranciaPx,
        )
        metricasFinal = evaluarSegmentacion(
            hough["mascara_elip_r"], hough["mascara_elip_g"], gtDisco, gtCopa,
            cajaRoi=loc["caja_roi"], toleranciaPx=toleranciaPx,
        )
    else:
        loc = v2.localizarYrecortarRoi(
            imgRgb, gtDisco, gtCopa, v2.SIGMA_GAUSS, v2.TAM_ROI, v2.SIGMA_FONDO, v2.UMBRAL_FOV,
        )
        usarMitadDerecha = loc["centro"][0] < (imgRgb.shape[1] // 2)
        otsuDisco, houghDisco = v2.segmentarDiscoPercentilAuto(
            loc["roi_r"], centroRoi=loc["centro_roi"], roiFov=loc["roi_fov"],
            usarMitadDerecha=usarMitadDerecha,
        )
        copaRadial = v2.detectarCopaV2(
            loc["roi_rgb"], houghDisco,
            usarMitadDerecha=usarMitadDerecha,
            numRadios=v2.NUM_RADIOS_COPA, anguloMax=v2.ANGULO_MAX_RADIOS,
            tamCierre1d=v2.TAM_CIERRE_1D_RADIO, fraccionSalto=v2.FRACCION_SALTO_RIM,
        )
        metricasLoc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gtDisco)
        metricasOtsu = evaluarSegmentacion(
            otsuDisco["cierre_r"], copaRadial["mascara_copa"], gtDisco, gtCopa,
            cajaRoi=loc["caja_roi"], toleranciaPx=toleranciaPx,
        )
        metricasFinal = evaluarSegmentacion(
            houghDisco["mascara_elip_r"], copaRadial["mascara_copa"], gtDisco, gtCopa,
            cajaRoi=loc["caja_roi"], toleranciaPx=toleranciaPx,
        )

    return {
        "imagen": idImagen,
        "localizacion": metricasLoc,
        "otsu": metricasOtsu,
        "hough": metricasFinal,
    }



'''Convierte el diccionario de resultados de una imagen en una fila plana para exportar a CSV.'''
def aplanarFila(resultado, infoIndice=None):
    etiquetaGt = infoIndice["label"] if infoIndice is not None else np.nan
    claseGt = ("Glaucoma" if etiquetaGt == 1 else "Ojo sano") if infoIndice is not None else "Desconocida"
    fila = {
        "imagen": resultado["imagen"],
        "etiqueta_gt": etiquetaGt,
        "clase_gt": claseGt,
        "loc_error_px": resultado["localizacion"]["error_centroide_px"],
        "loc_cobertura_roi": resultado["localizacion"]["cobertura_disco_roi"],
        "loc_disco_completo": int(resultado["localizacion"]["disco_completo_en_roi"]),
        "cdr_gt": resultado["hough"]["cdr"]["cdr_gt"],
    }
    for metodo in ("otsu", "hough"):
        for estructura in ("disco", "copa"):
            metricas = resultado[metodo][estructura]
            for clave in ("dice", "iou", "precision", "sensibilidad", "assd_px", "hd_px", "hd95_px", "bf_score"):
                fila[f"{metodo}_{estructura}_{clave}"] = metricas[clave]
        cdr = resultado[metodo]["cdr"]
        fila[f"{metodo}_cdr_pred"] = cdr["cdr_pred"]
        fila[f"{metodo}_cdr_error"] = cdr["error_cdr"]
        fila[f"{metodo}_cdr_abs_error"] = cdr["error_abs_cdr"]
    return fila



'''Calcula media, desviacion tipica y mediana de una columna ignorando posibles valores NaN.'''
def resumirColumna(filas, clave):
    valores = np.array([fila[clave] for fila in filas], dtype=np.float64)
    validos = valores[~np.isnan(valores)]
    if validos.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(validos)), float(np.std(validos)), float(np.median(validos))



'''Recalcula el umbral Youden optimo leyendo un CSV de dev guardado previamente.'''
def obtenerUmbralDesdeDevCsv(rutaCsvDev, etiquetasIndice):
    if not os.path.exists(rutaCsvDev) or not etiquetasIndice:
        return None
    etiquetas, scores = [], []
    with open(rutaCsvDev, newline="", encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            info = etiquetasIndice.get(fila["imagen"])
            if info is None:
                continue
            etiquetas.append(int(info["label"]))
            scores.append(float(fila["hough_cdr_pred"]))
    if not etiquetas:
        return None
    return elegirUmbralYouden(etiquetas, scores)["umbral_cdr"]



'''Anade a cada fila la prediccion binaria (Ojo sano / Glaucoma) y si es VP, VN, FP o FN.'''
def anotarClasificacionEnFilas(filas, umbralCdr):
    for fila in filas:
        etiquetaPred, clasePred = clasificarGlaucomaCdr(fila["hough_cdr_pred"], umbralCdr)
        fila["umbral_cdr"] = umbralCdr
        fila["etiqueta_pred"] = etiquetaPred if etiquetaPred is not None else np.nan
        fila["clase_pred"] = clasePred

        gt = fila["etiqueta_gt"]
        if etiquetaPred is None or (isinstance(gt, float) and np.isnan(gt)):
            fila["resultado_clasificacion"] = "N/A"
        elif int(gt) == 1 and etiquetaPred == 1:
            fila["resultado_clasificacion"] = "VP"
        elif int(gt) == 0 and etiquetaPred == 0:
            fila["resultado_clasificacion"] = "VN"
        elif int(gt) == 0 and etiquetaPred == 1:
            fila["resultado_clasificacion"] = "FP"
        else:
            fila["resultado_clasificacion"] = "FN"



'''Imprime por consola el resumen de clasificacion binaria, matriz de confusion y tabla por imagen.'''
def imprimirTablaClasificacionYroc(filas, nombreConjunto, clasificacion, roc, origenUmbral):
    imprimirSeccion(
        f"6. CLASIFICACION BINARIA (OJO SANO vs. GLAUCOMA) Y CURVA ROC - split='{nombreConjunto}'",
        ancho=118,
    )
    print(f"  * Umbral CDR aplicado : {clasificacion['umbral_cdr']:.4f} ({origenUmbral})")
    print(
        f"  * Discriminacion ROC  : ROC-AUC = {roc['auc']:.3f} | "
        f"Exactitud = {100 * clasificacion['exactitud']:.1f} % ({clasificacion['vp'] + clasificacion['vn']}/{clasificacion['n_total']}) | "
        f"Sensibilidad = {100 * clasificacion['sensibilidad']:.1f} % | "
        f"Especificidad = {100 * clasificacion['especificidad']:.1f} % | "
        f"Youden J = {clasificacion['youden_j']:.3f}"
    )

    print("\n  Matriz de confusion (VP, FN, VN, FP):")
    filasCm = [
        [
            "VP (Glaucoma -> Glaucoma)",
            f"{clasificacion['vp']}",
            f"{clasificacion['pct_vp_clase']:.1f} % ({clasificacion['vp']}/{clasificacion['n_glaucoma']})",
            f"{clasificacion['pct_vp_total']:.1f} % ({clasificacion['vp']}/{clasificacion['n_total']})",
        ],
        [
            "FN (Glaucoma -> Ojo sano)",
            f"{clasificacion['fn']}",
            f"{clasificacion['pct_fn_clase']:.1f} % ({clasificacion['fn']}/{clasificacion['n_glaucoma']})",
            f"{clasificacion['pct_fn_total']:.1f} % ({clasificacion['fn']}/{clasificacion['n_total']})",
        ],
        None,
        [
            "VN (Ojo sano -> Ojo sano)",
            f"{clasificacion['vn']}",
            f"{clasificacion['pct_vn_clase']:.1f} % ({clasificacion['vn']}/{clasificacion['n_normal']})",
            f"{clasificacion['pct_vn_total']:.1f} % ({clasificacion['vn']}/{clasificacion['n_total']})",
        ],
        [
            "FP (Ojo sano -> Glaucoma)",
            f"{clasificacion['fp']}",
            f"{clasificacion['pct_fp_clase']:.1f} % ({clasificacion['fp']}/{clasificacion['n_normal']})",
            f"{clasificacion['pct_fp_total']:.1f} % ({clasificacion['fp']}/{clasificacion['n_total']})",
        ],
    ]
    imprimirTabla(
        ["Categoria (Real -> Predicho)", "N. imagenes", "% sobre su clase", "% sobre el total"],
        filasCm,
        alineaciones=["<", ">", ">", ">"],
    )

    print("\n  Resultado por imagen (salida esperada vs. salida obtenida):")
    filasImg = []
    for fila in filas:
        filasImg.append([
            fila["imagen"],
            fila["clase_gt"],
            f"{fila['cdr_gt']:.3f}",
            f"{fila['hough_cdr_pred']:.3f}",
            fila["clase_pred"],
            fila["resultado_clasificacion"],
        ])
    imprimirTabla(
        ["Imagen", "Esperado (GT)", "CDR GT", "CDR Pred.", "Prediccion", "Resultado"],
        filasImg,
        alineaciones=["<", "<", ">", ">", "<", "^"],
    )



'''Imprime todas las tablas resumen de localizacion, segmentacion, CDR y peores casos.'''
def imprimirTablaResumen(filas, nombreConjunto, toleranciaPx, version="v1", clasificacion=None, roc=None, origenUmbral=""):
    total = len(filas)
    completos = sum(fila["loc_disco_completo"] for fila in filas)
    errMedia, errDesv, errMed = resumirColumna(filas, "loc_error_px")

    imprimirSeccion(f"1. CONFIGURACION EVALUADA ({version.upper()}) - split='{nombreConjunto}' ({total} imagenes)", ancho=118)
    etqDiscoOtsu = "Otsu R" if version == "v1" else f"Otsu R (techo auto P{min(v2.PERCENTILES_CANDIDATOS)}-P{max(v2.PERCENTILES_CANDIDATOS)})"
    print(f"  * Disco : Gauss FOV (sigma={v1.SIGMA_FONDO}) + {etqDiscoOtsu} + Apertura ({v1.TAM_APERTURA}px) + limpiarBordes + Cierre ({v1.TAM_CIERRE}px) + comp. principal + Hough mitad limpia")
    if version == "v1":
        print(
            f"  * Copa  : Canal {v1.CANAL_COPA} + Cierre grises ({v1.TAM_CIERRE_VASOS}px) + Sin rampa + "
            f"Convex Hull + Hough centro (sigma={v1.SIGMA_CENTRO_COPA}*R)"
        )
    else:
        print(
            f"  * Copa  : Perfiles radiales RGB en mitad limpia ({v2.NUM_RADIOS_COPA} radios +-{v2.ANGULO_MAX_RADIOS} grados) + "
            f"Cierre 1D ({v2.TAM_CIERRE_1D_RADIO}) + Salto desde rim ({v2.FRACCION_SALTO_RIM:.2f})"
        )

    imprimirSeccion("2. METRICAS DE LOCALIZACION DEL DISCO (ROI)", ancho=118)
    imprimirTabla(
        ["Discos 100 % en ROI", "Error centroide (Media +- Desv.)", "Error centroide (Mediana)"],
        [[
            f"{completos}/{total} ({100 * completos / total:.1f} %)",
            f"{errMedia:.1f} +- {errDesv:.1f} px",
            f"{errMed:.1f} px",
        ]],
        alineaciones=["^", ">", ">"],
    )

    imprimirSeccion(f"3. METRICAS DE SEGMENTACION - Media +- Desv. (Mediana) | tol={toleranciaPx:.0f} px", ancho=118)
    metodosCopa = [("otsu", "Otsu + Convex Hull"), ("hough", "Hough Elipses")] if version == "v1" else [("hough", "Perfiles RGB (V2)")]
    metodosDisco = [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]

    filasSeg = []
    for idxEst, (claveEst, nombreEst, listaMet) in enumerate([
        ("disco", "Disco", metodosDisco),
        ("copa", "Copa", metodosCopa),
    ]):
        if idxEst > 0:
            filasSeg.append(None)
        for metodo, nombreMetodo in listaMet:
            diceM, diceS, diceMed = resumirColumna(filas, f"{metodo}_{claveEst}_dice")
            iouM, iouS, iouMed = resumirColumna(filas, f"{metodo}_{claveEst}_iou")
            assdM, assdS, assdMed = resumirColumna(filas, f"{metodo}_{claveEst}_assd_px")
            hd95M, hd95S, hd95Med = resumirColumna(filas, f"{metodo}_{claveEst}_hd95_px")
            hdM, hdS, hdMed = resumirColumna(filas, f"{metodo}_{claveEst}_hd_px")
            bfM, bfS, bfMed = resumirColumna(filas, f"{metodo}_{claveEst}_bf_score")
            filasSeg.append([
                f"{nombreEst} - {nombreMetodo}",
                f"{diceM:.3f}+-{diceS:.3f} ({diceMed:.3f})",
                f"{iouM:.3f}+-{iouS:.3f} ({iouMed:.3f})",
                f"{assdM:.1f}+-{assdS:.1f} ({assdMed:.1f})",
                f"{hd95M:.1f}+-{hd95S:.1f} ({hd95Med:.1f})",
                f"{hdM:.1f}+-{hdS:.1f} ({hdMed:.1f})",
                f"{bfM:.3f}+-{bfS:.3f} ({bfMed:.3f})",
            ])
    imprimirTabla(
        ["Estructura / Metodo", "Dice", "IoU", "ASSD (px)", "HD95 (px)", "HD (px)", f"BF@{toleranciaPx:.0f}px"],
        filasSeg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    imprimirSeccion("4. METRICAS DE RATIO COPA-DISCO (CDR VERTICAL)", ancho=118)
    metodosCdr = [("otsu", "Otsu + Convex Hull"), ("hough", "Hough Elipses")] if version == "v1" else [("hough", "Disco Hough + Copa RGB")]
    filasCdr = []
    for metodo, nombreMetodo in metodosCdr:
        maeMedia, maeDesv, maeMed = resumirColumna(filas, f"{metodo}_cdr_abs_error")
        sesgoMedio, _, _ = resumirColumna(filas, f"{metodo}_cdr_error")
        cdrGt = np.array([fila["cdr_gt"] for fila in filas], dtype=np.float64)
        cdrPred = np.array([fila[f"{metodo}_cdr_pred"] for fila in filas], dtype=np.float64)
        validos = ~np.isnan(cdrGt) & ~np.isnan(cdrPred)
        corrR = float(np.corrcoef(cdrGt[validos], cdrPred[validos])[0, 1]) if np.sum(validos) > 1 else np.nan
        filasCdr.append([
            nombreMetodo,
            f"{maeMedia:.4f} +- {maeDesv:.4f}",
            f"{maeMed:.4f}",
            f"{sesgoMedio:+.4f}",
            f"{corrR:.3f}",
        ])
    imprimirTabla(
        ["Metodo", "MAE (Media +- Desv.)", "MAE (Mediana)", "Sesgo medio", "Pearson r"],
        filasCdr,
        alineaciones=["<", ">", ">", ">", ">"],
    )

    imprimirSeccion("5. 5 PEORES IMAGENES (POR ASSD)", ancho=118)
    filasPeores = []
    for idxEst, (claveEst, nombreEst) in enumerate([("disco", "Disco"), ("copa", "Copa")]):
        if idxEst > 0:
            filasPeores.append(None)
        claveAssd = f"hough_{claveEst}_assd_px"
        peores = sorted(
            filas,
            key=lambda fila: np.inf if np.isnan(fila[claveAssd]) else fila[claveAssd],
            reverse=True,
        )[:5]
        for fila in peores:
            filasPeores.append([
                nombreEst,
                fila["imagen"],
                f"{fila[f'hough_{claveEst}_dice']:.3f}",
                f"{fila[claveAssd]:.1f} px",
                f"{fila[f'hough_{claveEst}_hd95_px']:.1f} px",
            ])
    imprimirTabla(
        ["Estructura", "Imagen", "Dice", "ASSD", "HD95"],
        filasPeores,
        alineaciones=["<", "<", ">", ">", ">"],
    )

    if clasificacion is not None and roc is not None:
        imprimirTablaClasificacionYroc(filas, nombreConjunto, clasificacion, roc, origenUmbral)



'''Guarda la lista de filas de metricas en un archivo CSV.'''
def guardarCsv(filas, rutaCsv):
    os.makedirs(os.path.dirname(rutaCsv), exist_ok=True)
    with open(rutaCsv, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nResultados por imagen guardados en: {rutaCsv}")



'''Evalua un lote completo (dev o test), calcula clasificacion/ROC y muestra las tablas.'''
def evaluarLote(nombreLote, idsImagenes, etiquetasIndice, version, espejo, toleranciaPx, umbralFijo=None, origenUmbralFijo=None):
    umbralRef = umbralFijo if umbralFijo is not None else (
        v1.UMBRAL_CDR_GLAUCOMA if version == "v1" else v2.UMBRAL_CDR_GLAUCOMA
    )
    filas = []
    for indice, idImagen in enumerate(idsImagenes, start=1):
        res = evaluarImagen(idImagen, version=version, espejo=espejo, toleranciaPx=toleranciaPx)
        infoGt = etiquetasIndice.get(idImagen)
        fila = aplanarFila(res, infoIndice=infoGt)
        filas.append(fila)
        _, predTxt = clasificarGlaucomaCdr(fila["hough_cdr_pred"], umbralRef)
        print(
            f"[{nombreLote.upper()} {indice:02d}/{len(idsImagenes)}] {idImagen} | "
            f"Disco Dice={res['hough']['disco']['dice']:.3f} | "
            f"Copa Dice={res['hough']['copa']['dice']:.3f} | "
            f"CDR={fila['hough_cdr_pred']:.3f} (GT={fila['cdr_gt']:.3f}) | "
            f"Pred: {predTxt:<8s} (Real: {fila['clase_gt']})"
        )

    validas = [f for f in filas if not (isinstance(f["etiqueta_gt"], float) and np.isnan(f["etiqueta_gt"]))]
    clasificacion, roc, origenUmbral = None, None, ""
    if validas:
        yTrue = [int(f["etiqueta_gt"]) for f in validas]
        scores = [float(f["hough_cdr_pred"]) for f in validas]
        # El umbral Youden se calibra solo en dev y se congela para test
        if umbralFijo is not None:
            umbralUsado = float(umbralFijo)
            origenUmbral = origenUmbralFijo or "umbral fijado"
        elif nombreLote == "dev":
            youden = elegirUmbralYouden(yTrue, scores)
            umbralUsado = youden["umbral_cdr"]
            origenUmbral = "indice de Youden optimo calibrado en dev"
        else:
            umbralUsado = float(umbralRef)
            origenUmbral = origenUmbralFijo or "umbral Youden calibrado en dev"

        anotarClasificacionEnFilas(filas, umbralUsado)
        clasificacion = evaluarClasificacionBinaria(yTrue, scores, umbralUsado)
        roc = calcularCurvaRoc(yTrue, scores)

    imprimirTablaResumen(
        filas, nombreLote, toleranciaPx, version=version,
        clasificacion=clasificacion, roc=roc, origenUmbral=origenUmbral,
    )
    return {
        "nombre": nombreLote,
        "filas": filas,
        "clasificacion": clasificacion,
        "roc": roc,
    }



'''Lee los argumentos por terminal, evalua el lote indicado y guarda CSV, ROC y matriz de confusion.'''
def main():
    parser = argparse.ArgumentParser(description="Evaluacion cuantitativa y curva ROC sobre split.json")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Version a evaluar: v1 (Convex Hull) o v2 (Perfiles RGB)")
    parser.add_argument("--split", choices=["dev", "test", "ambos"], default="dev", help="Lote a evaluar: dev, test o ambos")
    parser.add_argument("--umbral-cdr", type=float, default=None, help="Umbral manual de CDR para clasificar Glaucoma")
    parser.add_argument("--mirror", action="store_true", help="Aplicar reflexion horizontal a las imagenes")
    parser.add_argument("--tol", type=float, default=v1.TOLERANCIA_FRONTERA_PX, help="Tolerancia en pixeles para el BF-score")
    parser.add_argument("--no-mostrar", action="store_true", help="Guardar graficas sin abrir ventanas interactivas")
    argumentos = parser.parse_args()

    with open(RUTA_SPLIT, encoding="utf-8") as archivo:
        splits = json.load(archivo)
    etiquetasIndice = cargarEtiquetasIndice(RUTA_INDEX)

    etiqueta = v1.ETIQUETA_METODO if argumentos.version == "v1" else v2.ETIQUETA_METODO
    sufijoEspejo = "_mirror" if argumentos.mirror else ""
    rutaCsvDev = os.path.join(v1.CARPETA_SALIDA, f"metricas_dev_{etiqueta}{sufijoEspejo}.csv")

    lotesAEjecutar = ["dev", "test"] if argumentos.split == "ambos" else [argumentos.split]
    umbralCalibradoDev = argumentos.umbral_cdr
    origenUmbral = "indicado por --umbral-cdr" if argumentos.umbral_cdr is not None else None

    resultadosLotes = []
    for nombreLote in lotesAEjecutar:
        umbralLote = umbralCalibradoDev
        origenLote = origenUmbral

        # Si evaluamos solo test sin pasar umbral manual, reutilizamos el calibrado en dev
        if nombreLote == "test" and umbralLote is None:
            umbralCsv = obtenerUmbralDesdeDevCsv(rutaCsvDev, etiquetasIndice)
            if umbralCsv is not None:
                umbralLote = umbralCsv
                origenLote = "indice de Youden calibrado en dev (leido del CSV de dev)"
            else:
                umbralLote = v1.UMBRAL_CDR_GLAUCOMA if argumentos.version == "v1" else v2.UMBRAL_CDR_GLAUCOMA
                origenLote = "indice de Youden precalibrado en dev"

        resLote = evaluarLote(
            nombreLote, splits[nombreLote], etiquetasIndice,
            version=argumentos.version, espejo=argumentos.mirror, toleranciaPx=argumentos.tol,
            umbralFijo=umbralLote, origenUmbralFijo=origenLote,
        )
        resultadosLotes.append(resLote)

        # Congelamos el umbral encontrado en dev para aplicarlo en test si se ejecutan ambos
        if nombreLote == "dev" and umbralCalibradoDev is None and resLote["clasificacion"] is not None:
            umbralCalibradoDev = resLote["clasificacion"]["umbral_cdr"]
            origenUmbral = "indice de Youden calibrado en dev (congelado para test)"

        rutaCsv = os.path.join(v1.CARPETA_SALIDA, f"metricas_{nombreLote}_{etiqueta}{sufijoEspejo}.csv")
        guardarCsv(resLote["filas"], rutaCsv)

    # Generamos y guardamos la curva ROC y la matriz de confusion
    curvasRoc = [
        {"nombre": f"{r['nombre']} (n={len(r['filas'])})", "roc": r["roc"], "clasificacion": r["clasificacion"]}
        for r in resultadosLotes
        if r["roc"] is not None
    ]
    if curvasRoc:
        etiquetaSplit = "dev_y_test" if argumentos.split == "ambos" else argumentos.split
        os.makedirs(v1.CARPETA_SALIDA, exist_ok=True)

        tituloRoc = f"Curva ROC ({argumentos.version.upper()}) - Lote: {argumentos.split}"
        figRoc = crearFiguraCurvaRoc(curvasRoc, titulo=tituloRoc)
        rutaRoc = os.path.join(v1.CARPETA_SALIDA, f"roc_{etiquetaSplit}_{etiqueta}{sufijoEspejo}.png")
        figRoc.savefig(rutaRoc, dpi=150, bbox_inches="tight")
        print(f"Curva ROC guardada en: {rutaRoc}")

        tituloCm = f"Matriz de Confusion ({argumentos.version.upper()}) - Lote: {argumentos.split}"
        figCm = crearFiguraMatrizConfusion(curvasRoc, titulo=tituloCm)
        rutaCm = os.path.join(v1.CARPETA_SALIDA, f"matriz_confusion_{etiquetaSplit}_{etiqueta}{sufijoEspejo}.png")
        figCm.savefig(rutaCm, dpi=150, bbox_inches="tight")
        print(f"Matriz de confusion guardada en: {rutaCm}")

        if argumentos.no_mostrar:
            plt.close(figRoc)
            plt.close(figCm)
        else:
            plt.show()


if __name__ == "__main__":
    main()
