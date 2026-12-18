import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def mascaraRoiAImagen(mascaraRoi, cajaRoi, formaImg):
    """Coloca una mascara de la ROI en su posicion dentro de la imagen completa."""
    x1, y1, x2, y2 = cajaRoi
    completa = np.zeros(formaImg[:2], dtype=np.uint8)
    completa[y1:y2, x1:x2] = (mascaraRoi > 0).astype(np.uint8)
    return completa


def extraerFrontera(mascaraBin):
    """Borde interior de 1 pixel de una mascara binaria."""
    mascara = (mascaraBin > 0).astype(np.uint8)
    # Con borde constante a 0 el contorno se conserva aunque la mascara toque el limite de la imagen
    erosion = cv2.erode(mascara, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mascara - erosion).astype(np.uint8)


def distanciasFrontera(pred, gt):
    """Distancias en pixeles de cada punto del contorno predicho al real y viceversa (None si alguno esta vacio)."""
    fronteraPred = extraerFrontera(pred)
    fronteraGt = extraerFrontera(gt)
    if not np.any(fronteraPred) or not np.any(fronteraGt):
        return None, None, fronteraPred, fronteraGt

    # distance_transform_edt mide la distancia al pixel a cero mas cercano, por eso invertimos los contornos
    distPredAGt = distance_transform_edt(fronteraGt == 0)[fronteraPred == 1]
    distGtAPred = distance_transform_edt(fronteraPred == 0)[fronteraGt == 1]
    return distPredAGt, distGtAPred, fronteraPred, fronteraGt


def evaluarLocalizacion(centroPred, cajaRoi, gtDisco):
    """Error del centro detectado y fraccion del disco real que queda dentro de la ROI."""
    filas, cols = np.nonzero(gtDisco)
    if cols.size == 0:
        return {"error_centroide_px": np.nan, "cobertura_disco_roi": np.nan, "disco_completo_en_roi": False}

    errorCentroide = float(np.hypot(float(centroPred[0]) - float(cols.mean()), float(centroPred[1]) - float(filas.mean())))

    x1, y1, x2, y2 = cajaRoi
    areaGt = int(np.count_nonzero(gtDisco))
    areaEnRoi = int(np.count_nonzero(gtDisco[y1:y2, x1:x2]))
    return {
        "error_centroide_px": errorCentroide,
        "cobertura_disco_roi": float(areaEnRoi / areaGt),
        "disco_completo_en_roi": bool(areaEnRoi == areaGt),
    }


def metricasRegion(pred, gt):
    """Dice, IoU, precision y sensibilidad entre dos mascaras binarias."""
    mascaraPred = pred > 0
    mascaraGt = gt > 0
    aciertos = int(np.count_nonzero(mascaraPred & mascaraGt))
    falsosPos = int(np.count_nonzero(mascaraPred & ~mascaraGt))
    falsosNeg = int(np.count_nonzero(~mascaraPred & mascaraGt))

    if aciertos + falsosPos + falsosNeg == 0:
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "sensibilidad": 1.0}

    return {
        "dice": float((2.0 * aciertos) / (2 * aciertos + falsosPos + falsosNeg)),
        "iou": float(aciertos / (aciertos + falsosPos + falsosNeg)),
        "precision": float(aciertos / (aciertos + falsosPos)) if (aciertos + falsosPos) > 0 else 0.0,
        "sensibilidad": float(aciertos / (aciertos + falsosNeg)) if (aciertos + falsosNeg) > 0 else 0.0,
    }


def metricasFrontera(pred, gt, toleranciaPx):
    """ASSD, Hausdorff (HD y HD95) y BF-score entre los contornos predicho y real."""
    distPredAGt, distGtAPred, fronteraPred, fronteraGt = distanciasFrontera(pred, gt)

    # Casos con alguna mascara vacia
    if distPredAGt is None:
        if not np.any(fronteraPred) and not np.any(fronteraGt):
            return {"assd_px": 0.0, "hd_px": 0.0, "hd95_px": 0.0, "bf_score": 1.0}
        return {"assd_px": np.nan, "hd_px": np.nan, "hd95_px": np.nan, "bf_score": 0.0}

    # Unimos ambos sentidos (pred -> GT y GT -> pred) para que las distancias sean simetricas
    distanciasSimetricas = np.concatenate([distPredAGt, distGtAPred])

    # BF-score: media armonica del % de puntos de cada contorno a menos de toleranciaPx del otro
    precFrontera = float(np.mean(distPredAGt <= toleranciaPx))
    sensFrontera = float(np.mean(distGtAPred <= toleranciaPx))
    suma = precFrontera + sensFrontera
    bfScore = (2.0 * precFrontera * sensFrontera / suma) if suma > 0 else 0.0

    return {
        "assd_px": float(np.mean(distanciasSimetricas)),
        "hd_px": float(max(np.max(distPredAGt), np.max(distGtAPred))),
        "hd95_px": float(np.percentile(distanciasSimetricas, 95)),
        "bf_score": float(bfScore),
    }


def mapaErrorFrontera(pred, gt):
    """Mapa con la distancia de cada punto del contorno predicho al contorno real (NaN fuera del contorno)."""
    distPredAGt, _, fronteraPred, fronteraGt = distanciasFrontera(pred, gt)
    mapaError = np.full(pred.shape[:2], np.nan, dtype=np.float32)
    if distPredAGt is not None:
        mapaError[fronteraPred == 1] = distPredAGt
    return mapaError, fronteraGt


def alturaMascara(mascaraBin):
    """Altura vertical en pixeles de una mascara (fila inferior - fila superior + 1)."""
    filas = np.nonzero(mascaraBin)[0]
    if filas.size == 0:
        return 0
    return int(filas.max() - filas.min() + 1)


def evaluarCdr(predDisco, predCopa, gtDisco, gtCopa):
    """CDR vertical predicho y real, con su error."""
    alturaDiscoPred, alturaCopaPred = alturaMascara(predDisco), alturaMascara(predCopa)
    alturaDiscoGt, alturaCopaGt = alturaMascara(gtDisco), alturaMascara(gtCopa)
    cdrPred = float(alturaCopaPred / alturaDiscoPred) if alturaDiscoPred > 0 else np.nan
    cdrGt = float(alturaCopaGt / alturaDiscoGt) if alturaDiscoGt > 0 else np.nan

    errorCdr = np.nan if (np.isnan(cdrPred) or np.isnan(cdrGt)) else float(cdrPred - cdrGt)
    return {
        "cdr_pred": cdrPred,
        "cdr_gt": cdrGt,
        "error_cdr": errorCdr,
        "error_abs_cdr": float(abs(errorCdr)) if not np.isnan(errorCdr) else np.nan,
        "altura_disco_pred": alturaDiscoPred,
        "altura_copa_pred": alturaCopaPred,
        "altura_disco_gt": alturaDiscoGt,
        "altura_copa_gt": alturaCopaGt,
    }


def evaluarSegmentacion(predDisco, predCopa, gtDisco, gtCopa, cajaRoi, toleranciaPx):
    """Evalua disco, copa y CDR llevando antes las mascaras de la ROI a la imagen completa."""
    predDisco = mascaraRoiAImagen(predDisco, cajaRoi, gtDisco.shape)
    predCopa = mascaraRoiAImagen(predCopa, cajaRoi, gtCopa.shape)
    return {
        "disco": {**metricasRegion(predDisco, gtDisco), **metricasFrontera(predDisco, gtDisco, toleranciaPx)},
        "copa": {**metricasRegion(predCopa, gtCopa), **metricasFrontera(predCopa, gtCopa, toleranciaPx)},
        "cdr": evaluarCdr(predDisco, predCopa, gtDisco, gtCopa),
    }


def clasificarGlaucomaCdr(cdrPred, umbralCdr):
    """Glaucoma (1) si el CDR supera el umbral, Ojo sano (0) si no."""
    if cdrPred is None or np.isnan(cdrPred):
        return None, "Indeterminado"
    return (1, "Glaucoma") if float(cdrPred) >= float(umbralCdr) else (0, "Ojo sano")


def quitarNan(etiquetasGt, scoresCdr):
    """Convierte a arrays y descarta las imagenes sin CDR valido."""
    yTrue = np.asarray(etiquetasGt, dtype=np.int64)
    scores = np.asarray(scoresCdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    return yTrue[validos], scores[validos]


def evaluarClasificacionBinaria(etiquetasGt, scoresCdr, umbralCdr):
    """Matriz de confusion (VP, FN, VN, FP), exactitud, sensibilidad, especificidad e indice J de Youden."""
    yTrue, scores = quitarNan(etiquetasGt, scoresCdr)
    yPred = (scores >= float(umbralCdr)).astype(np.int64)
    vp = int(np.sum((yTrue == 1) & (yPred == 1)))
    fn = int(np.sum((yTrue == 1) & (yPred == 0)))
    vn = int(np.sum((yTrue == 0) & (yPred == 0)))
    fp = int(np.sum((yTrue == 0) & (yPred == 1)))

    sensibilidad = (vp / (vp + fn)) if (vp + fn) > 0 else np.nan
    especificidad = (vn / (vn + fp)) if (vn + fp) > 0 else np.nan
    total = vp + fn + vn + fp
    return {
        "umbral_cdr": float(umbralCdr),
        "vp": vp, "fn": fn, "vn": vn, "fp": fp,
        "n_glaucoma": vp + fn, "n_normal": vn + fp, "n_total": total,
        "sensibilidad": float(sensibilidad),
        "especificidad": float(especificidad),
        "exactitud": float((vp + vn) / total) if total > 0 else np.nan,
        "youden_j": float(sensibilidad + especificidad - 1.0) if ((vp + fn) > 0 and (vn + fp) > 0) else np.nan,
    }


def calcularCurvaRoc(etiquetasGt, scoresCdr):
    """Puntos (FPR, TPR) de la curva ROC y su area (AUC) por la regla del trapecio."""
    yTrue, scores = quitarNan(etiquetasGt, scoresCdr)
    numPos = int(np.sum(yTrue == 1))
    numNeg = int(np.sum(yTrue == 0))
    if numPos == 0 or numNeg == 0:
        return {"fpr": np.array([0.0, 1.0]), "tpr": np.array([0.0, 1.0]), "auc": np.nan}

    # Probamos como umbral cada valor de CDR, de mayor a menor
    umbrales = np.concatenate(([np.inf], np.unique(scores)[::-1], [-np.inf]))
    tprs = np.array([np.sum((scores >= u) & (yTrue == 1)) / numPos for u in umbrales])
    fprs = np.array([np.sum((scores >= u) & (yTrue == 0)) / numNeg for u in umbrales])
    auc = float(np.sum(np.diff(fprs) * 0.5 * (tprs[:-1] + tprs[1:])))
    return {"fpr": fprs, "tpr": tprs, "auc": auc}


def elegirUmbralYouden(etiquetasGt, scoresCdr):
    """Umbral de CDR que maximiza J = Sensibilidad + Especificidad - 1.

    Se prueban los puntos medios entre CDR consecutivos. Si varios umbrales empatan en J,
    se elige el que deja la sensibilidad y la especificidad mas equilibradas y, si siguen
    empatados, el mas cercano al punto medio entre el CDR medio de cada clase.
    """
    yTrue, scores = quitarNan(etiquetasGt, scoresCdr)
    numPos = int(np.sum(yTrue == 1))
    numNeg = int(np.sum(yTrue == 0))
    if numPos == 0 or numNeg == 0:
        return {"umbral_cdr": 0.60, "youden_j": np.nan}

    puntoMedioClases = 0.5 * (float(np.mean(scores[yTrue == 1])) + float(np.mean(scores[yTrue == 0])))
    ordenados = np.unique(scores)
    if ordenados.size == 1:
        candidatos = ordenados.astype(np.float64)
    else:
        medios = 0.5 * (ordenados[:-1] + ordenados[1:])
        candidatos = np.concatenate(([ordenados[0] - 1e-3], medios, [ordenados[-1] + 1e-3]))

    mejorClave, mejorUmbral, mejorJ = None, None, None
    for umbral in candidatos:
        predPos = scores >= umbral
        sens = float(np.sum(predPos & (yTrue == 1)) / numPos)
        esp = float(np.sum((~predPos) & (yTrue == 0)) / numNeg)
        valorJ = sens + esp - 1.0
        clave = (round(valorJ, 12), -round(abs(sens - esp), 12), -abs(float(umbral) - puntoMedioClases))
        if mejorClave is None or clave > mejorClave:
            mejorClave, mejorUmbral, mejorJ = clave, float(umbral), valorJ

    return {"umbral_cdr": mejorUmbral, "youden_j": float(mejorJ)}
