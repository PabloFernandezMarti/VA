import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


# --- Utilidades de máscaras y fronteras ---

def mascaraRoiAImagen(mascara_roi, caja_roi, forma_img):
    """Coloca una máscara recortada en la ROI de vuelta en las coordenadas de la imagen completa."""
    x1, y1, x2, y2 = caja_roi
    completa = np.zeros(forma_img[:2], dtype=np.uint8)
    completa[y1:y2, x1:x2] = (mascara_roi > 0).astype(np.uint8)
    return completa


def extraerFrontera(mascara_bin):
    """Extrae el borde interior de 1 píxel restando la máscara erosionada a la original."""
    mascara = (mascara_bin > 0).astype(np.uint8)
    kernel_3 = np.ones((3, 3), np.uint8)
    # Usar borde exterior constante a 0 para no perder contorno si la máscara toca el límite de la imagen
    erosion = cv2.erode(mascara, kernel_3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mascara - erosion).astype(np.uint8)


def calcularDistanciasFrontera(pred, gt):
    """Calcula las distancias euclídeas (en píxeles) entre el contorno predicho y el contorno GT."""
    frontera_pred = extraerFrontera(pred)
    frontera_gt = extraerFrontera(gt)

    filas_pred, cols_pred = np.nonzero(frontera_pred)
    filas_gt, cols_gt = np.nonzero(frontera_gt)
    if cols_pred.size == 0 or cols_gt.size == 0:
        vacio = np.array([], dtype=np.float64)
        return vacio, vacio, frontera_pred, frontera_gt

    # Recortar a la caja mínima que engloba ambos contornos para acelerar el cálculo sin perder exactitud
    y_min = max(0, int(min(filas_pred.min(), filas_gt.min())) - 1)
    y_max = min(pred.shape[0], int(max(filas_pred.max(), filas_gt.max())) + 2)
    x_min = max(0, int(min(cols_pred.min(), cols_gt.min())) - 1)
    x_max = min(pred.shape[1], int(max(cols_pred.max(), cols_gt.max())) + 2)

    borde_pred_recorte = frontera_pred[y_min:y_max, x_min:x_max]
    borde_gt_recorte = frontera_gt[y_min:y_max, x_min:x_max]

    # Transformada de distancia: para cada píxel calcula a cuántos píxeles está del contorno más cercano
    # (distance_transform_edt mide distancia a los ceros, por eso se invierte con "== 0")
    mapa_dist_a_gt = distance_transform_edt(borde_gt_recorte == 0)
    mapa_dist_a_pred = distance_transform_edt(borde_pred_recorte == 0)

    # Quedarse con la distancia desde cada píxel del borde predicho al borde GT (y viceversa)
    dist_pred_a_gt = mapa_dist_a_gt[borde_pred_recorte == 1]
    dist_gt_a_pred = mapa_dist_a_pred[borde_gt_recorte == 1]

    return dist_pred_a_gt, dist_gt_a_pred, frontera_pred, frontera_gt


# --- Métricas de localización del disco y la ROI ---

def evaluarLocalizacion(centro_pred, caja_roi, gt_disco):
    """Mide el error del centro detectado y qué porcentaje del disco GT queda dentro de la ROI."""
    filas, cols = np.nonzero(gt_disco)
    if cols.size == 0:
        return {
            "centro_gt": (np.nan, np.nan),
            "error_centroide_px": np.nan,
            "cobertura_disco_roi": np.nan,
            "disco_completo_en_roi": False,
        }

    # Distancia euclídea entre el centro detectado y el centroide real del disco GT
    cx_gt, cy_gt = float(cols.mean()), float(filas.mean())
    cx_pred, cy_pred = float(centro_pred[0]), float(centro_pred[1])
    error_centroide = float(np.hypot(cx_pred - cx_gt, cy_pred - cy_gt))

    # Fracción de píxeles del disco GT que caen dentro del recorte de la ROI
    x1, y1, x2, y2 = caja_roi
    area_gt = int(np.count_nonzero(gt_disco))
    area_en_roi = int(np.count_nonzero(gt_disco[y1:y2, x1:x2]))
    cobertura = area_en_roi / area_gt

    return {
        "centro_gt": (cx_gt, cy_gt),
        "error_centroide_px": error_centroide,
        "cobertura_disco_roi": float(cobertura),
        "disco_completo_en_roi": bool(area_en_roi == area_gt),
    }


# --- Métricas de segmentación (región y frontera) ---

def metricasRegion(pred, gt):
    """Calcula Dice, IoU, precisión y sensibilidad comparando dos máscaras binarias."""
    mascara_pred = pred > 0
    mascara_gt = gt > 0

    aciertos = int(np.count_nonzero(mascara_pred & mascara_gt))
    falsos_pos = int(np.count_nonzero(mascara_pred & ~mascara_gt))
    falsos_neg = int(np.count_nonzero(~mascara_pred & mascara_gt))

    if aciertos + falsos_pos + falsos_neg == 0:
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "sensibilidad": 1.0}

    dice = (2.0 * aciertos) / (2 * aciertos + falsos_pos + falsos_neg)
    iou = aciertos / (aciertos + falsos_pos + falsos_neg)
    precision = aciertos / (aciertos + falsos_pos) if (aciertos + falsos_pos) > 0 else 0.0
    sensibilidad = aciertos / (aciertos + falsos_neg) if (aciertos + falsos_neg) > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "sensibilidad": float(sensibilidad),
    }


def metricasFrontera(pred, gt, tolerancia_px=5.0):
    """Calcula métricas de contorno en píxeles: ASSD, Hausdorff (HD y HD95) y BF-score."""
    dist_pred_a_gt, dist_gt_a_pred, frontera_pred, frontera_gt = calcularDistanciasFrontera(pred, gt)

    # Casos límite cuando alguna de las dos máscaras está vacía
    vacia_pred = not np.any(frontera_pred)
    vacia_gt = not np.any(frontera_gt)
    if vacia_pred and vacia_gt:
        return {
            "assd_px": 0.0, "hd_px": 0.0, "hd95_px": 0.0,
            "precision_frontera": 1.0, "sensibilidad_frontera": 1.0, "bf_score": 1.0,
            "tolerancia_px": float(tolerancia_px),
        }
    if vacia_pred or vacia_gt:
        return {
            "assd_px": np.nan, "hd_px": np.nan, "hd95_px": np.nan,
            "precision_frontera": 0.0, "sensibilidad_frontera": 0.0, "bf_score": 0.0,
            "tolerancia_px": float(tolerancia_px),
        }

    # Distancias simétricas juntando ambos sentidos (pred -> GT y GT -> pred)
    distancias_simetricas = np.concatenate([dist_pred_a_gt, dist_gt_a_pred])
    assd = float(np.mean(distancias_simetricas))
    hd = float(max(np.max(dist_pred_a_gt), np.max(dist_gt_a_pred)))
    hd95 = float(np.percentile(distancias_simetricas, 95))

    # Fracción de contorno que queda dentro de la tolerancia permitida (en píxeles)
    prec_frontera = float(np.mean(dist_pred_a_gt <= tolerancia_px))
    sens_frontera = float(np.mean(dist_gt_a_pred <= tolerancia_px))
    suma = prec_frontera + sens_frontera
    bf_score = (2.0 * prec_frontera * sens_frontera / suma) if suma > 0 else 0.0

    return {
        "assd_px": assd,
        "hd_px": hd,
        "hd95_px": hd95,
        "precision_frontera": prec_frontera,
        "sensibilidad_frontera": sens_frontera,
        "bf_score": float(bf_score),
        "tolerancia_px": float(tolerancia_px),
    }


def evaluarMascara(pred, gt, tolerancia_px=5.0):
    """Combina las métricas de región y de frontera en un único diccionario."""
    resultados = {}
    resultados.update(metricasRegion(pred, gt))
    resultados.update(metricasFrontera(pred, gt, tolerancia_px=tolerancia_px))
    return resultados


def mapaErrorFrontera(pred, gt):
    """Genera un mapa 2D con la distancia (px) de cada píxel del contorno predicho al contorno GT."""
    frontera_pred = extraerFrontera(pred)
    frontera_gt = extraerFrontera(gt)
    mapa_error = np.full(pred.shape[:2], np.nan, dtype=np.float32)

    if np.any(frontera_pred) and np.any(frontera_gt):
        mapa_dist_a_gt = distance_transform_edt(frontera_gt == 0)
        mapa_error[frontera_pred == 1] = mapa_dist_a_gt[frontera_pred == 1]

    return mapa_error, frontera_pred, frontera_gt


# --- Cálculo y evaluación del CDR (ratio copa-disco vertical) ---

def calcularAlturaMascara(mascara_bin):
    """Devuelve la altura vertical (en píxeles) de una máscara binaria."""
    filas = np.nonzero(mascara_bin)[0]
    if filas.size == 0:
        return 0
    return int(filas.max() - filas.min() + 1)


def calcularCdr(mascara_disco, mascara_copa):
    """Calcula el ratio copa-disco vertical (altura de la copa dividida entre altura del disco)."""
    altura_disco = calcularAlturaMascara(mascara_disco)
    altura_copa = calcularAlturaMascara(mascara_copa)
    cdr = (altura_copa / altura_disco) if altura_disco > 0 else np.nan
    return float(cdr), altura_disco, altura_copa


def evaluarCdr(pred_disco, pred_copa, gt_disco, gt_copa):
    """Compara el CDR predicho frente al CDR real del Ground Truth."""
    cdr_pred, altura_disco_pred, altura_copa_pred = calcularCdr(pred_disco, pred_copa)
    cdr_gt, altura_disco_gt, altura_copa_gt = calcularCdr(gt_disco, gt_copa)

    if np.isnan(cdr_pred) or np.isnan(cdr_gt):
        error_cdr = np.nan
        error_abs_cdr = np.nan
    else:
        error_cdr = float(cdr_pred - cdr_gt)
        error_abs_cdr = float(abs(error_cdr))

    return {
        "cdr_pred": cdr_pred,
        "cdr_gt": cdr_gt,
        "error_cdr": error_cdr,
        "error_abs_cdr": error_abs_cdr,
        "altura_disco_pred": altura_disco_pred,
        "altura_copa_pred": altura_copa_pred,
        "altura_disco_gt": altura_disco_gt,
        "altura_copa_gt": altura_copa_gt,
    }


# --- Clasificación binaria (Ojo sano vs. Glaucoma), matriz de confusión y curva ROC ---

def clasificarGlaucomaCdr(cdr_pred, umbral_cdr):
    """Clasifica una imagen como glaucoma (1) u ojo sano (0) a partir del CDR vertical."""
    if cdr_pred is None or np.isnan(cdr_pred):
        return None, "Indeterminado"
    es_glaucoma = bool(float(cdr_pred) >= float(umbral_cdr))
    return (1, "Glaucoma") if es_glaucoma else (0, "Ojo sano")


def evaluarClasificacionBinaria(etiquetas_gt, scores_cdr, umbral_cdr):
    """Calcula VP, VN, FP, FN, porcentajes por clase/total, exactitud, sensibilidad y especificidad."""
    y_true = np.asarray(etiquetas_gt, dtype=np.int64)
    scores = np.asarray(scores_cdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    y_true = y_true[validos]
    scores = scores[validos]

    y_pred = (scores >= float(umbral_cdr)).astype(np.int64)
    vp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    vn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))

    n_glaucoma = vp + fn
    n_normal = vn + fp
    n_total = n_glaucoma + n_normal

    sensibilidad = (vp / n_glaucoma) if n_glaucoma > 0 else np.nan
    especificidad = (vn / n_normal) if n_normal > 0 else np.nan
    exactitud = ((vp + vn) / n_total) if n_total > 0 else np.nan
    youden_j = (sensibilidad + especificidad - 1.0) if (n_glaucoma > 0 and n_normal > 0) else np.nan

    return {
        "umbral_cdr": float(umbral_cdr),
        "vp": vp,
        "fn": fn,
        "vn": vn,
        "fp": fp,
        "n_glaucoma": n_glaucoma,
        "n_normal": n_normal,
        "n_total": n_total,
        "pct_vp_clase": (100.0 * vp / n_glaucoma) if n_glaucoma > 0 else np.nan,
        "pct_fn_clase": (100.0 * fn / n_glaucoma) if n_glaucoma > 0 else np.nan,
        "pct_vn_clase": (100.0 * vn / n_normal) if n_normal > 0 else np.nan,
        "pct_fp_clase": (100.0 * fp / n_normal) if n_normal > 0 else np.nan,
        "pct_vp_total": (100.0 * vp / n_total) if n_total > 0 else np.nan,
        "pct_fn_total": (100.0 * fn / n_total) if n_total > 0 else np.nan,
        "pct_vn_total": (100.0 * vn / n_total) if n_total > 0 else np.nan,
        "pct_fp_total": (100.0 * fp / n_total) if n_total > 0 else np.nan,
        "sensibilidad": float(sensibilidad),
        "especificidad": float(especificidad),
        "exactitud": float(exactitud),
        "youden_j": float(youden_j),
    }


def calcularCurvaRoc(etiquetas_gt, scores_cdr):
    """Calcula los puntos (FPR, TPR), umbrales y el área bajo la curva ROC (ROC-AUC)."""
    y_true = np.asarray(etiquetas_gt, dtype=np.int64)
    scores = np.asarray(scores_cdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    y_true = y_true[validos]
    scores = scores[validos]

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return {
            "fpr": np.array([0.0, 1.0], dtype=np.float64),
            "tpr": np.array([0.0, 1.0], dtype=np.float64),
            "umbrales": np.array([np.inf, -np.inf], dtype=np.float64),
            "auc": np.nan,
        }

    # Evaluar todos los umbrales únicos en orden descendente (gestiona empates con segmentos diagonales exactos)
    unicos = np.unique(scores)[::-1]
    umbrales = np.concatenate(([np.inf], unicos, [-np.inf]))
    fprs = np.empty(umbrales.size, dtype=np.float64)
    tprs = np.empty(umbrales.size, dtype=np.float64)

    for idx, umbral in enumerate(umbrales):
        pred_pos = scores >= umbral
        tprs[idx] = np.sum(pred_pos & (y_true == 1)) / n_pos
        fprs[idx] = np.sum(pred_pos & (y_true == 0)) / n_neg

    # Área bajo la curva por regla del trapecio (compatible con NumPy 1.x y 2.x)
    auc = float(np.sum(np.diff(fprs) * 0.5 * (tprs[:-1] + tprs[1:])))
    return {
        "fpr": fprs,
        "tpr": tprs,
        "umbrales": umbrales,
        "auc": auc,
    }


def elegirUmbralYouden(etiquetas_gt, scores_cdr):
    """Elige el umbral de CDR que maximiza el índice de Youden (J = Sensibilidad + Especificidad - 1)."""
    y_true = np.asarray(etiquetas_gt, dtype=np.int64)
    scores = np.asarray(scores_cdr, dtype=np.float64)
    validos = ~np.isnan(scores)
    y_true = y_true[validos]
    scores = scores[validos]

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return {"umbral_cdr": 0.60, "youden_j": np.nan, "sensibilidad": np.nan, "especificidad": np.nan}

    # Punto medio entre medias de clase para desempatar cortes equivalentes con igual equilibrio
    punto_medio_clases = 0.5 * (float(np.mean(scores[y_true == 1])) + float(np.mean(scores[y_true == 0])))
    ordenados = np.unique(scores)
    if ordenados.size == 1:
        candidatos = np.array([float(ordenados[0])], dtype=np.float64)
    else:
        medios = 0.5 * (ordenados[:-1] + ordenados[1:])
        candidatos = np.concatenate(([ordenados[0] - 1e-3], medios, [ordenados[-1] + 1e-3]))

    mejor = None
    for umbral in candidatos:
        pred_pos = scores >= umbral
        sens = float(np.sum(pred_pos & (y_true == 1)) / n_pos)
        esp = float(np.sum((~pred_pos) & (y_true == 0)) / n_neg)
        j = sens + esp - 1.0
        # Priorizar: 1) mayor J; 2) mayor equilibrio |sens - esp|; 3) cercanía al punto medio entre medias de clase
        clave = (round(j, 12), -round(abs(sens - esp), 12), -abs(float(umbral) - punto_medio_clases))
        if mejor is None or clave > mejor[0]:
            mejor = (clave, float(umbral), j, sens, esp)

    _, umbral_opt, j_opt, sens_opt, esp_opt = mejor
    return {
        "umbral_cdr": umbral_opt,
        "youden_j": float(j_opt),
        "sensibilidad": float(sens_opt),
        "especificidad": float(esp_opt),
    }


# --- Evaluación conjunta ---

def evaluarSegmentacion(pred_disco, pred_copa, gt_disco, gt_copa, caja_roi=None, tolerancia_px=5.0):
    """Evalúa disco, copa y CDR proyectando antes las predicciones de la ROI a la imagen completa."""
    if caja_roi is not None:
        pred_disco = mascaraRoiAImagen(pred_disco, caja_roi, gt_disco.shape)
        pred_copa = mascaraRoiAImagen(pred_copa, caja_roi, gt_copa.shape)

    return {
        "disco": evaluarMascara(pred_disco, gt_disco, tolerancia_px=tolerancia_px),
        "copa": evaluarMascara(pred_copa, gt_copa, tolerancia_px=tolerancia_px),
        "cdr": evaluarCdr(pred_disco, pred_copa, gt_disco, gt_copa),
    }
