import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


# ==============================================================================
# UTILIDADES DE MÁSCARAS Y FRONTERAS
# ==============================================================================
def mascaraRoiAImagen(mascara_roi, bbox, forma_img):
    """Proyecta una máscara binaria de la ROI a las coordenadas de la imagen completa."""
    x1, y1, x2, y2 = bbox
    completa = np.zeros(forma_img[:2], dtype=np.uint8)
    completa[y1:y2, x1:x2] = (mascara_roi > 0).astype(np.uint8)
    return completa


def extraerFrontera(mascara_bin):
    """
    Extrae la frontera interior (1 píxel) mediante resta morfológica A - (A ⊖ B).
    Usa borde constante a 0 para no perder píxeles si la máscara toca el límite de la imagen.
    """
    m = (mascara_bin > 0).astype(np.uint8)
    kernel_3 = np.ones((3, 3), np.uint8)
    erosion = cv2.erode(m, kernel_3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (m - erosion).astype(np.uint8)


def calcularDistanciasFrontera(pred, gt):
    """
    Calcula las distancias euclídeas entre las fronteras de pred y gt usando la
    transformada de distancia euclídea (EDT) sobre la caja que engloba ambas máscaras.

    Devuelve:
      - d_pred_a_gt: array 1D con la distancia de cada píxel de ∂pred a ∂gt.
      - d_gt_a_pred: array 1D con la distancia de cada píxel de ∂gt a ∂pred.
      - frontera_pred, frontera_gt: fronteras binarias en el tamaño original.
    """
    frontera_pred = extraerFrontera(pred)
    frontera_gt = extraerFrontera(gt)

    ys_p, xs_p = np.nonzero(frontera_pred)
    ys_g, xs_g = np.nonzero(frontera_gt)

    if xs_p.size == 0 or xs_g.size == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), frontera_pred, frontera_gt

    # Acotar la EDT a la región que engloba ambas fronteras (resultado exacto y mucho más rápido)
    y_min = max(0, int(min(ys_p.min(), ys_g.min())) - 1)
    y_max = min(pred.shape[0], int(max(ys_p.max(), ys_g.max())) + 2)
    x_min = max(0, int(min(xs_p.min(), xs_g.min())) - 1)
    x_max = min(pred.shape[1], int(max(xs_p.max(), xs_g.max())) + 2)

    fp_crop = frontera_pred[y_min:y_max, x_min:x_max]
    fg_crop = frontera_gt[y_min:y_max, x_min:x_max]

    edt_gt = distance_transform_edt(fg_crop == 0)
    edt_pred = distance_transform_edt(fp_crop == 0)

    d_pred_a_gt = edt_gt[fp_crop == 1]
    d_gt_a_pred = edt_pred[fg_crop == 1]

    return d_pred_a_gt, d_gt_a_pred, frontera_pred, frontera_gt


# ==============================================================================
# OBJETIVO 4a: MÉTRICAS DE LOCALIZACIÓN DEL DISCO Y ROI
# ==============================================================================
def evaluarLocalizacion(centro_pred, bbox, gt_disco):
    """
    Evalúa la localización del disco óptico y el recorte de la ROI frente a gt_disco:
      - error_centroide_px: distancia euclídea entre el centro detectado y el centroide del GT.
      - cobertura_disco_roi: proporción [0, 1] del área del disco GT contenida en la ROI.
      - disco_completo_en_roi: True si el 100 % del disco GT queda dentro de la ROI.
    """
    ys, xs = np.nonzero(gt_disco)
    if xs.size == 0:
        return {
            "centro_gt": (np.nan, np.nan),
            "error_centroide_px": np.nan,
            "cobertura_disco_roi": np.nan,
            "disco_completo_en_roi": False,
        }

    cx_gt, cy_gt = float(xs.mean()), float(ys.mean())
    cx_pred, cy_pred = float(centro_pred[0]), float(centro_pred[1])
    error_centroide = float(np.hypot(cx_pred - cx_gt, cy_pred - cy_gt))

    x1, y1, x2, y2 = bbox
    area_gt = int(np.count_nonzero(gt_disco))
    area_en_roi = int(np.count_nonzero(gt_disco[y1:y2, x1:x2]))
    cobertura = area_en_roi / area_gt

    return {
        "centro_gt": (cx_gt, cy_gt),
        "error_centroide_px": error_centroide,
        "cobertura_disco_roi": float(cobertura),
        "disco_completo_en_roi": bool(area_en_roi == area_gt),
    }


# ==============================================================================
# OBJETIVO 4b: MÉTRICAS DE SEGMENTACIÓN (REGIÓN + FRONTERA)
# ==============================================================================
def metricasRegion(pred, gt):
    """Calcula Dice, IoU (Jaccard), Precisión y Sensibilidad (Recall) entre dos máscaras binarias."""
    p = pred > 0
    g = gt > 0

    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))

    if tp + fp + fn == 0:
        return {"dice": 1.0, "iou": 1.0, "precision": 1.0, "sensibilidad": 1.0}

    dice = (2.0 * tp) / (2 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    sensibilidad = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "sensibilidad": float(sensibilidad),
    }


def metricasFrontera(pred, gt, tolerancia_px=5.0):
    """
    Calcula métricas de validación de contornos enfocadas en la frontera de las máscaras:
      - assd_px: Distancia Media Simétrica de Frontera (Average Symmetric Surface Distance, px).
      - hd_px:   Distancia de Hausdorff (peor error de frontera, px).
      - hd95_px: Distancia de Hausdorff al percentil 95 (robusta a picos aislados, px).
      - precision_frontera:    fracción de ∂pred a distancia <= tolerancia_px de ∂gt.
      - sensibilidad_frontera: fracción de ∂gt a distancia <= tolerancia_px de ∂pred.
      - bf_score:              Boundary F1-score (media armónica de precisión y sensibilidad en frontera).
    """
    d_p2g, d_g2p, frontera_pred, frontera_gt = calcularDistanciasFrontera(pred, gt)

    vacia_pred = not np.any(frontera_pred)
    vacia_gt = not np.any(frontera_gt)
    if vacia_pred and vacia_gt:
        return {
            "assd_px": 0.0,
            "hd_px": 0.0,
            "hd95_px": 0.0,
            "precision_frontera": 1.0,
            "sensibilidad_frontera": 1.0,
            "bf_score": 1.0,
            "tolerancia_px": float(tolerancia_px),
        }
    if vacia_pred or vacia_gt:
        return {
            "assd_px": np.nan,
            "hd_px": np.nan,
            "hd95_px": np.nan,
            "precision_frontera": 0.0,
            "sensibilidad_frontera": 0.0,
            "bf_score": 0.0,
            "tolerancia_px": float(tolerancia_px),
        }

    distancias_sim = np.concatenate([d_p2g, d_g2p])
    assd = float(np.mean(distancias_sim))
    hd = float(max(np.max(d_p2g), np.max(d_g2p)))
    hd95 = float(np.percentile(distancias_sim, 95))

    prec_b = float(np.mean(d_p2g <= tolerancia_px))
    sens_b = float(np.mean(d_g2p <= tolerancia_px))
    bf_score = (2.0 * prec_b * sens_b / (prec_b + sens_b)) if (prec_b + sens_b) > 0 else 0.0

    return {
        "assd_px": assd,
        "hd_px": hd,
        "hd95_px": hd95,
        "precision_frontera": prec_b,
        "sensibilidad_frontera": sens_b,
        "bf_score": float(bf_score),
        "tolerancia_px": float(tolerancia_px),
    }


def evaluarMascara(pred, gt, tolerancia_px=5.0):
    """Combina métricas de región (Dice, IoU, etc.) y de frontera (ASSD, HD, HD95, BF-score)."""
    res = {}
    res.update(metricasRegion(pred, gt))
    res.update(metricasFrontera(pred, gt, tolerancia_px=tolerancia_px))
    return res


def mapaErrorFrontera(pred, gt):
    """
    Devuelve (mapa_dist, frontera_pred, frontera_gt) en coordenadas de entrada (p. ej. ROI),
    donde mapa_dist contiene en cada píxel de frontera_pred su distancia euclídea (px) a frontera_gt
    y np.nan en el resto, pensado para visualizar dónde falla exactamente el contorno.
    """
    frontera_pred = extraerFrontera(pred)
    frontera_gt = extraerFrontera(gt)
    mapa = np.full(pred.shape[:2], np.nan, dtype=np.float32)

    if np.any(frontera_pred) and np.any(frontera_gt):
        edt_gt = distance_transform_edt(frontera_gt == 0)
        mapa[frontera_pred == 1] = edt_gt[frontera_pred == 1]

    return mapa, frontera_pred, frontera_gt


# ==============================================================================
# OBJETIVO 3 y 4c: CÁLCULO Y EVALUACIÓN DEL CDR (CUP-TO-DISC RATIO)
# ==============================================================================
def calcularAlturaMascara(mascara_bin):
    """Calcula la altura vertical (en píxeles) de una máscara binaria."""
    ys = np.nonzero(mascara_bin)[0]
    if ys.size == 0:
        return 0
    return int(ys.max() - ys.min() + 1)


def calcularCdr(mascara_disco, mascara_copa):
    """Calcula el ratio copa-disco vertical (altura_copa / altura_disco)."""
    h_disco = calcularAlturaMascara(mascara_disco)
    h_copa = calcularAlturaMascara(mascara_copa)
    cdr = (h_copa / h_disco) if h_disco > 0 else np.nan
    return float(cdr), h_disco, h_copa


def evaluarCdr(pred_disco, pred_copa, gt_disco, gt_copa):
    """Calcula el CDR predicho, el CDR de referencia y sus errores (con signo y absoluto)."""
    cdr_pred, h_disco_pred, h_copa_pred = calcularCdr(pred_disco, pred_copa)
    cdr_gt, h_disco_gt, h_copa_gt = calcularCdr(gt_disco, gt_copa)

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
        "altura_disco_pred": h_disco_pred,
        "altura_copa_pred": h_copa_pred,
        "altura_disco_gt": h_disco_gt,
        "altura_copa_gt": h_copa_gt,
    }


# ==============================================================================
# EVALUACIÓN COMPLETA DE UNA SEGMENTACIÓN (DISCO + COPA + CDR)
# ==============================================================================
def evaluarSegmentacion(pred_disco, pred_copa, gt_disco, gt_copa, bbox=None, tolerancia_px=5.0):
    """
    Evalúa conjuntamente disco, copa y CDR.
    Si se proporciona bbox, proyecta primero pred_disco y pred_copa desde la ROI
    a las coordenadas de la imagen completa para evaluar siempre sobre el GT completo.
    """
    if bbox is not None:
        pred_disco = mascaraRoiAImagen(pred_disco, bbox, gt_disco.shape)
        pred_copa = mascaraRoiAImagen(pred_copa, bbox, gt_copa.shape)

    return {
        "disco": evaluarMascara(pred_disco, gt_disco, tolerancia_px=tolerancia_px),
        "copa": evaluarMascara(pred_copa, gt_copa, tolerancia_px=tolerancia_px),
        "cdr": evaluarCdr(pred_disco, pred_copa, gt_disco, gt_copa),
    }
