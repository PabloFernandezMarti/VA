import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


'''Coloca una mascara recortada en la ROI de vuelta en las coordenadas de la imagen completa.'''
def mascaraRoiAImagen(mascaraRoi, cajaRoi, formaImg):
    x1, y1, x2, y2 = cajaRoi
    completa = np.zeros(formaImg[:2], dtype=np.uint8)
    completa[y1:y2, x1:x2] = (mascaraRoi > 0).astype(np.uint8)
    return completa


'''Extrae el borde interior de 1 pixel de una mascara binaria.'''
def extraerFrontera(mascaraBin):
    mascara = (mascaraBin > 0).astype(np.uint8)
    kernel3 = np.ones((3, 3), np.uint8)
    # Rellenamos el borde exterior con ceros para conservar el contorno si toca el limite de la imagen
    erosion = cv2.erode(mascara, kernel3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mascara - erosion).astype(np.uint8)


'''Calcula las distancias euclideas en pixeles entre el contorno predicho y el contorno real.'''
def calcularDistanciasFrontera(pred, gt):
    fronteraPred = extraerFrontera(pred)
    fronteraGt = extraerFrontera(gt)

    filasPred, colsPred = np.nonzero(fronteraPred)
    filasGt, colsGt = np.nonzero(fronteraGt)
    if colsPred.size == 0 or colsGt.size == 0:
        vacio = np.array([], dtype=np.float64)
        return vacio, vacio, fronteraPred, fronteraGt

    # Recortamos a la caja minima que contiene ambos contornos para calcular mas rapido
    yMin = max(0, int(min(filasPred.min(), filasGt.min())) - 1)
    yMax = min(pred.shape[0], int(max(filasPred.max(), filasGt.max())) + 2)
    xMin = max(0, int(min(colsPred.min(), colsGt.min())) - 1)
    xMax = min(pred.shape[1], int(max(colsPred.max(), colsGt.max())) + 2)

    bordePredRecorte = fronteraPred[yMin:yMax, xMin:xMax]
    bordeGtRecorte = fronteraGt[yMin:yMax, xMin:xMax]

    # distance_transform_edt mide la distancia a los ceros, por eso invertimos la mascara
    mapaDistAGt = distance_transform_edt(bordeGtRecorte == 0)
    mapaDistAPred = distance_transform_edt(bordePredRecorte == 0)

    distPredAGt = mapaDistAGt[bordePredRecorte == 1]
    distGtAPred = mapaDistAPred[bordeGtRecorte == 1]

    return distPredAGt, distGtAPred, fronteraPred, fronteraGt


'''Evalua el error del centro detectado y que fraccion del disco real entra dentro de la ROI.'''
def evaluarLocalizacion(centroPred, cajaRoi, gtDisco):
    filas, cols = np.nonzero(gtDisco)
    if cols.size == 0:
        return {
            "centro_gt": (np.nan, np.nan),
            "error_centroide_px": np.nan,
            "cobertura_disco_roi": np.nan,
            "disco_completo_en_roi": False,
        }

    # Distancia en pixeles entre el centro estimado y el centro real del disco
    cxGt, cyGt = float(cols.mean()), float(filas.mean())
    cxPred, cyPred = float(centroPred[0]), float(centroPred[1])
    errorCentroide = float(np.hypot(cxPred - cxGt, cyPred - cyGt))

    # Porcentaje de pixeles del disco real que caen dentro de la ROI recortada
    x1, y1, x2, y2 = cajaRoi
    areaGt = int(np.count_nonzero(gtDisco))
    areaEnRoi = int(np.count_nonzero(gtDisco[y1:y2, x1:x2]))
    cobertura = areaEnRoi / areaGt

    return {
        "centro_gt": (cxGt, cyGt),
        "error_centroide_px": errorCentroide,
        "cobertura_disco_roi": float(cobertura),
        "disco_completo_en_roi": bool(areaEnRoi == areaGt),
    }


'''Calcula Dice, IoU, precision y sensibilidad comparando dos mascaras binarias.'''
def metricasRegion(pred, gt):
    mascaraPred = pred > 0
    mascaraGt = gt > 0

    aciertos = int(np.count_nonzero(mascaraPred & mascaraGt))
    falsosPos = int(np.count_nonzero(mascaraPred & ~mascaraGt))
    falsosNeg = int(np.count_nonzero(~mascaraPred & mascaraGt))

    if aciertos + falsosPos + falsosNeg == 0:
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "sensibilidad": 1.0}

    dice = (2.0 * aciertos) / (2 * aciertos + falsosPos + falsosNeg)
    iou = aciertos / (aciertos + falsosPos + falsosNeg)
    precision = aciertos / (aciertos + falsosPos) if (aciertos + falsosPos) > 0 else 0.0
    sensibilidad = aciertos / (aciertos + falsosNeg) if (aciertos + falsosNeg) > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "sensibilidad": float(sensibilidad),
    }


'''Calcula las metricas de contorno en pixeles: ASSD, Hausdorff (HD y HD95) y BF-score.'''
def metricasFrontera(pred, gt, toleranciaPx=5.0):
    distPredAGt, distGtAPred, fronteraPred, fronteraGt = calcularDistanciasFrontera(pred, gt)

    # Controlamos los casos en los que alguna mascara viene vacia
    vaciaPred = not np.any(fronteraPred)
    vaciaGt = not np.any(fronteraGt)
    if vaciaPred and vaciaGt:
        return {
            "assd_px": 0.0, "hd_px": 0.0, "hd95_px": 0.0,
            "precision_frontera": 1.0, "sensibilidad_frontera": 1.0, "bf_score": 1.0,
            "tolerancia_px": float(toleranciaPx),
        }
    if vaciaPred or vaciaGt:
        return {
            "assd_px": np.nan, "hd_px": np.nan, "hd95_px": np.nan,
            "precision_frontera": 0.0, "sensibilidad_frontera": 0.0, "bf_score": 0.0,
            "tolerancia_px": float(toleranciaPx),
        }

    # Unimos ambos sentidos (pred -> GT y GT -> pred) para obtener distancias simetricas
    distanciasSimetricas = np.concatenate([distPredAGt, distGtAPred])
    assd = float(np.mean(distanciasSimetricas))
    hd = float(max(np.max(distPredAGt), np.max(distGtAPred)))
    hd95 = float(np.percentile(distanciasSimetricas, 95))

    # Porcentaje de puntos de contorno que quedan a menos de toleranciaPx del contorno real
    precFrontera = float(np.mean(distPredAGt <= toleranciaPx))
    sensFrontera = float(np.mean(distGtAPred <= toleranciaPx))
    suma = precFrontera + sensFrontera
    bfScore = (2.0 * precFrontera * sensFrontera / suma) if suma > 0 else 0.0

    return {
        "assd_px": assd,
        "hd_px": hd,
        "hd95_px": hd95,
        "precision_frontera": precFrontera,
        "sensibilidad_frontera": sensFrontera,
        "bf_score": float(bfScore),
        "tolerancia_px": float(toleranciaPx),
    }


'''Agrupa las metricas de region y de frontera de una mascara en un solo diccionario.'''
def evaluarMascara(pred, gt, toleranciaPx=5.0):
    resultados = {}
    resultados.update(metricasRegion(pred, gt))
    resultados.update(metricasFrontera(pred, gt, toleranciaPx=toleranciaPx))
    return resultados


'''Genera un mapa 2D con la distancia en pixeles desde cada punto del contorno predicho al real.'''
def mapaErrorFrontera(pred, gt):
    fronteraPred = extraerFrontera(pred)
    fronteraGt = extraerFrontera(gt)
    mapaError = np.full(pred.shape[:2], np.nan, dtype=np.float32)

    if np.any(fronteraPred) and np.any(fronteraGt):
        mapaDistAGt = distance_transform_edt(fronteraGt == 0)
        mapaError[fronteraPred == 1] = mapaDistAGt[fronteraPred == 1]

    return mapaError, fronteraPred, fronteraGt


'''Calcula la altura vertical en pixeles de una mascara binaria.'''
def calcularAlturaMascara(mascaraBin):
    filas = np.nonzero(mascaraBin)[0]
    if filas.size == 0:
        return 0
    return int(filas.max() - filas.min() + 1)


'''Calcula el cociente copa-disco vertical (CDR) a partir de las dos mascaras.'''
def calcularCdr(mascaraDisco, mascaraCopa):
    alturaDisco = calcularAlturaMascara(mascaraDisco)
    alturaCopa = calcularAlturaMascara(mascaraCopa)
    cdr = (alturaCopa / alturaDisco) if alturaDisco > 0 else np.nan
    return float(cdr), alturaDisco, alturaCopa


'''Compara el CDR predicho frente al CDR real del Ground Truth.'''
def evaluarCdr(predDisco, predCopa, gtDisco, gtCopa):
    cdrPred, alturaDiscoPred, alturaCopaPred = calcularCdr(predDisco, predCopa)
    cdrGt, alturaDiscoGt, alturaCopaGt = calcularCdr(gtDisco, gtCopa)

    if np.isnan(cdrPred) or np.isnan(cdrGt):
        errorCdr = np.nan
        errorAbsCdr = np.nan
    else:
        errorCdr = float(cdrPred - cdrGt)
        errorAbsCdr = float(abs(errorCdr))

    return {
        "cdr_pred": cdrPred,
        "cdr_gt": cdrGt,
        "error_cdr": errorCdr,
        "error_abs_cdr": errorAbsCdr,
        "altura_disco_pred": alturaDiscoPred,
        "altura_copa_pred": alturaCopaPred,
        "altura_disco_gt": alturaDiscoGt,
        "altura_copa_gt": alturaCopaGt,
    }


'''Clasifica una imagen como Glaucoma (1) u Ojo sano (0) segun el umbral de CDR.'''
def clasificarGlaucomaCdr(cdrPred, umbralCdr):
    if cdrPred is None or np.isnan(cdrPred):
        return None, "Indeterminado"
    esGlaucoma = bool(float(cdrPred) >= float(umbralCdr))
    return (1, "Glaucoma") if esGlaucoma else (0, "Ojo sano")


'''Calcula la matriz de confusion (VP, FN, VN, FP) y las metricas de clasificacion binaria.'''
def evaluarClasificacionBinaria(etiquetasGt, scoresCdr, umbralCdr):
    yTrue = np.asarray(etiquetasGt, dtype=np.int64)
    scores = np.asarray(scoresCdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    yTrue = yTrue[validos]
    scores = scores[validos]

    yPred = (scores >= float(umbralCdr)).astype(np.int64)
    vp = int(np.sum((yTrue == 1) & (yPred == 1)))
    fn = int(np.sum((yTrue == 1) & (yPred == 0)))
    vn = int(np.sum((yTrue == 0) & (yPred == 0)))
    fp = int(np.sum((yTrue == 0) & (yPred == 1)))

    numGlaucoma = vp + fn
    numNormal = vn + fp
    numTotal = numGlaucoma + numNormal

    sensibilidad = (vp / numGlaucoma) if numGlaucoma > 0 else np.nan
    especificidad = (vn / numNormal) if numNormal > 0 else np.nan
    exactitud = ((vp + vn) / numTotal) if numTotal > 0 else np.nan
    youdenJ = (sensibilidad + especificidad - 1.0) if (numGlaucoma > 0 and numNormal > 0) else np.nan

    return {
        "umbral_cdr": float(umbralCdr),
        "vp": vp,
        "fn": fn,
        "vn": vn,
        "fp": fp,
        "n_glaucoma": numGlaucoma,
        "n_normal": numNormal,
        "n_total": numTotal,
        "pct_vp_clase": (100.0 * vp / numGlaucoma) if numGlaucoma > 0 else np.nan,
        "pct_fn_clase": (100.0 * fn / numGlaucoma) if numGlaucoma > 0 else np.nan,
        "pct_vn_clase": (100.0 * vn / numNormal) if numNormal > 0 else np.nan,
        "pct_fp_clase": (100.0 * fp / numNormal) if numNormal > 0 else np.nan,
        "pct_vp_total": (100.0 * vp / numTotal) if numTotal > 0 else np.nan,
        "pct_fn_total": (100.0 * fn / numTotal) if numTotal > 0 else np.nan,
        "pct_vn_total": (100.0 * vn / numTotal) if numTotal > 0 else np.nan,
        "pct_fp_total": (100.0 * fp / numTotal) if numTotal > 0 else np.nan,
        "sensibilidad": float(sensibilidad),
        "especificidad": float(especificidad),
        "exactitud": float(exactitud),
        "youden_j": float(youdenJ),
    }


'''Calcula los puntos (FPR, TPR) de la curva ROC y el area bajo la curva (AUC).'''
def calcularCurvaRoc(etiquetasGt, scoresCdr):
    yTrue = np.asarray(etiquetasGt, dtype=np.int64)
    scores = np.asarray(scoresCdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    yTrue = yTrue[validos]
    scores = scores[validos]

    numPos = int(np.sum(yTrue == 1))
    numNeg = int(np.sum(yTrue == 0))
    if numPos == 0 or numNeg == 0:
        return {
            "fpr": np.array([0.0, 1.0], dtype=np.float64),
            "tpr": np.array([0.0, 1.0], dtype=np.float64),
            "umbrales": np.array([np.inf, -np.inf], dtype=np.float64),
            "auc": np.nan,
        }

    # Probamos todos los valores unicos de CDR de mayor a menor para construir la curva
    unicos = np.unique(scores)[::-1]
    umbrales = np.concatenate(([np.inf], unicos, [-np.inf]))
    fprs = np.empty(umbrales.size, dtype=np.float64)
    tprs = np.empty(umbrales.size, dtype=np.float64)

    for idx, umbral in enumerate(umbrales):
        predPos = scores >= umbral
        tprs[idx] = np.sum(predPos & (yTrue == 1)) / numPos
        fprs[idx] = np.sum(predPos & (yTrue == 0)) / numNeg

    # Calculamos el area bajo la curva usando la regla del trapecio
    auc = float(np.sum(np.diff(fprs) * 0.5 * (tprs[:-1] + tprs[1:])))
    return {
        "fpr": fprs,
        "tpr": tprs,
        "umbrales": umbrales,
        "auc": auc,
    }


'''Elige el umbral de CDR que maximiza el indice de Youden (Sensibilidad + Especificidad - 1).'''
def elegirUmbralYouden(etiquetasGt, scoresCdr):
    yTrue = np.asarray(etiquetasGt, dtype=np.int64)
    scores = np.asarray(scoresCdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    yTrue = yTrue[validos]
    scores = scores[validos]

    numPos = int(np.sum(yTrue == 1))
    numNeg = int(np.sum(yTrue == 0))
    if numPos == 0 or numNeg == 0:
        return {"umbral_cdr": 0.60, "youden_j": np.nan, "sensibilidad": np.nan, "especificidad": np.nan}

    # Punto medio entre ambas clases para desempatar si varios cortes dan la misma J
    puntoMedioClases = 0.5 * (float(np.mean(scores[yTrue == 1])) + float(np.mean(scores[yTrue == 0])))
    ordenados = np.unique(scores)
    if ordenados.size == 1:
        candidatos = np.array([float(ordenados[0])], dtype=np.float64)
    else:
        medios = 0.5 * (ordenados[:-1] + ordenados[1:])
        candidatos = np.concatenate(([ordenados[0] - 1e-3], medios, [ordenados[-1] + 1e-3]))

    mejor = None
    for umbral in candidatos:
        predPos = scores >= umbral
        sens = float(np.sum(predPos & (yTrue == 1)) / numPos)
        esp = float(np.sum((~predPos) & (yTrue == 0)) / numNeg)
        valorJ = sens + esp - 1.0
        # Priorizamos mayor J, luego mayor equilibrio entre clases y por ultimo cercania al punto medio
        clave = (round(valorJ, 12), -round(abs(sens - esp), 12), -abs(float(umbral) - puntoMedioClases))
        if mejor is None or clave > mejor[0]:
            mejor = (clave, float(umbral), valorJ, sens, esp)

    _, umbralOpt, jOpt, sensOpt, espOpt = mejor
    return {
        "umbral_cdr": umbralOpt,
        "youden_j": float(jOpt),
        "sensibilidad": float(sensOpt),
        "especificidad": float(espOpt),
    }


'''Evalua disco, copa y CDR llevando primero las mascaras de la ROI a la imagen completa.'''
def evaluarSegmentacion(predDisco, predCopa, gtDisco, gtCopa, cajaRoi=None, toleranciaPx=5.0):
    if cajaRoi is not None:
        predDisco = mascaraRoiAImagen(predDisco, cajaRoi, gtDisco.shape)
        predCopa = mascaraRoiAImagen(predCopa, cajaRoi, gtCopa.shape)

    return {
        "disco": evaluarMascara(predDisco, gtDisco, toleranciaPx=toleranciaPx),
        "copa": evaluarMascara(predCopa, gtCopa, toleranciaPx=toleranciaPx),
        "cdr": evaluarCdr(predDisco, predCopa, gtDisco, gtCopa),
    }
