import argparse
import csv
import json
import os
import numpy as np

from auxiliares import cargarImagenYgt
from main import (
    CANAL_COPA,
    CARPETA_MASCARAS,
    CARPETA_SALIDA,
    ESPEJO_COPA,
    ETIQUETA_METODO,
    QUITAR_RAMPA_COPA,
    SIGMA_CENTRO_COPA,
    SIGMA_FONDO,
    SIGMA_GAUSS,
    TAM_APERTURA,
    TAM_CIERRE,
    TAM_CIERRE_VASOS,
    TAM_ROI,
    TOLERANCIA_FRONTERA_PX,
    UMBRAL_FOV,
    USAR_HOUGH_CENTRO_COPA,
    ajustarHough,
    localizarYrecortarRoi,
    segmentarOtsuDosEtapas,
)
from metricas import evaluarLocalizacion, evaluarSegmentacion
from visualizacion import imprimirGuiaMetricas, imprimirSeccion, imprimirTabla

RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"


def evaluarImagen(id_imagen, espejo=False, tolerancia_px=TOLERANCIA_FRONTERA_PX):
    """Ejecuta el flujo completo sobre una imagen y devuelve todas sus métricas."""
    ruta_img = os.path.join(RUTA_IMAGENES, f"{id_imagen}.jpg")
    _, img_rgb, gt_disco, gt_copa = cargarImagenYgt(ruta_img, CARPETA_MASCARAS, espejo=espejo)

    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], loc["roi_b"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
        canal_copa=CANAL_COPA, tam_cierre_vasos=TAM_CIERRE_VASOS,
        quitar_rampa_copa=QUITAR_RAMPA_COPA,
    )
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(
        otsu["cierre_r"], otsu["cierre_g"],
        usar_mitad_derecha=usar_mitad_derecha,
        espejo_copa=ESPEJO_COPA,
        usar_hough_centro_copa=USAR_HOUGH_CENTRO_COPA,
        sigma_centro_copa=SIGMA_CENTRO_COPA,
    )

    metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
    metricas_otsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
    )
    metricas_hough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
        caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
    )

    return {
        "imagen": id_imagen,
        "localizacion": metricas_loc,
        "otsu": metricas_otsu,
        "hough": metricas_hough,
    }


def aplanarFila(resultado):
    """Convierte el diccionario de métricas de una imagen en una fila plana para exportar a CSV."""
    fila = {
        "imagen": resultado["imagen"],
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


def resumirColumna(filas, clave):
    """Calcula media, desviación típica y mediana de una columna ignorando posibles NaN."""
    valores = np.array([fila[clave] for fila in filas], dtype=np.float64)
    validos = valores[~np.isnan(valores)]
    if validos.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(validos)), float(np.std(validos)), float(np.median(validos))


def imprimirTablaResumen(filas, nombre_conjunto, tolerancia_px):
    """Imprime las tablas resumen de localización, segmentación, CDR, peores casos y guía."""
    total = len(filas)
    completos = sum(fila["loc_disco_completo"] for fila in filas)
    err_media, err_desv, err_med = resumirColumna(filas, "loc_error_px")

    # 1. Operaciones y configuración evaluada
    imprimirSeccion(f"1. CONFIGURACIÓN EVALUADA — split='{nombre_conjunto}' ({total} imágenes)", ancho=118)
    print(f"  * Disco : Gauss FOV (σ={SIGMA_FONDO}) + Otsu R + Apertura ({TAM_APERTURA}px) + limpiarBordes + Cierre ({TAM_CIERRE}px) + componentePrincipal + Hough mitad limpia")
    print(
        f"  * Copa  : Canal {CANAL_COPA} + Cierre grises ({TAM_CIERRE_VASOS}px) + Quitar rampa ({QUITAR_RAMPA_COPA}) + "
        f"Espejo ({ESPEJO_COPA}) + Hough centro ({USAR_HOUGH_CENTRO_COPA}, σ={SIGMA_CENTRO_COPA}·R)"
    )

    # 2. Localización ROI
    imprimirSeccion("2. MÉTRICAS DE LOCALIZACIÓN DEL DISCO (ROI)", ancho=118)
    imprimirTabla(
        ["Discos 100 % en ROI", "Error centroide (Media ± Desv.)", "Error centroide (Mediana)"],
        [[
            f"{completos}/{total} ({100 * completos / total:.1f} %)",
            f"{err_media:.1f} ± {err_desv:.1f} px",
            f"{err_med:.1f} px",
        ]],
        alineaciones=["^", ">", ">"],
    )

    # 3. Segmentación (Media ± Desv. (Mediana))
    imprimirSeccion(f"3. MÉTRICAS DE SEGMENTACIÓN — Media ± Desv. (Mediana) | tol={tolerancia_px:.0f} px", ancho=118)
    filas_seg = []
    for idx_est, (clave_est, nombre_est) in enumerate([("disco", "Disco"), ("copa", "Copa")]):
        if idx_est > 0:
            filas_seg.append(None)
        for metodo, nombre_metodo in [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]:
            dice_m, dice_s, dice_med = resumirColumna(filas, f"{metodo}_{clave_est}_dice")
            iou_m, iou_s, iou_med = resumirColumna(filas, f"{metodo}_{clave_est}_iou")
            assd_m, assd_s, assd_med = resumirColumna(filas, f"{metodo}_{clave_est}_assd_px")
            hd95_m, hd95_s, hd95_med = resumirColumna(filas, f"{metodo}_{clave_est}_hd95_px")
            hd_m, hd_s, hd_med = resumirColumna(filas, f"{metodo}_{clave_est}_hd_px")
            bf_m, bf_s, bf_med = resumirColumna(filas, f"{metodo}_{clave_est}_bf_score")
            filas_seg.append([
                f"{nombre_est} - {nombre_metodo}",
                f"{dice_m:.3f}±{dice_s:.3f} ({dice_med:.3f})",
                f"{iou_m:.3f}±{iou_s:.3f} ({iou_med:.3f})",
                f"{assd_m:.1f}±{assd_s:.1f} ({assd_med:.1f})",
                f"{hd95_m:.1f}±{hd95_s:.1f} ({hd95_med:.1f})",
                f"{hd_m:.1f}±{hd_s:.1f} ({hd_med:.1f})",
                f"{bf_m:.3f}±{bf_s:.3f} ({bf_med:.3f})",
            ])
    imprimirTabla(
        ["Estructura / Método", "Dice", "IoU", "ASSD (px)", "HD95 (px)", "HD (px)", f"BF@{tolerancia_px:.0f}px"],
        filas_seg,
        alineaciones=["<", ">", ">", ">", ">", ">", ">"],
    )

    # 4. CDR vertical
    imprimirSeccion("4. MÉTRICAS DE RATIO COPA-DISCO (CDR VERTICAL)", ancho=118)
    filas_cdr = []
    for metodo, nombre_metodo in [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]:
        mae_media, mae_desv, mae_med = resumirColumna(filas, f"{metodo}_cdr_abs_error")
        sesgo_medio, _, _ = resumirColumna(filas, f"{metodo}_cdr_error")
        filas_cdr.append([
            nombre_metodo,
            f"{mae_media:.4f} ± {mae_desv:.4f}",
            f"{mae_med:.4f}",
            f"{sesgo_medio:+.4f}",
        ])
    imprimirTabla(
        ["Método", "MAE (Media ± Desv.)", "MAE (Mediana)", "Sesgo medio"],
        filas_cdr,
        alineaciones=["<", ">", ">", ">"],
    )

    # 5. Peores casos en Hough Elipses
    imprimirSeccion("5. 5 PEORES IMÁGENES EN HOUGH ELIPSES (POR ASSD)", ancho=118)
    filas_peores = []
    for idx_est, (clave_est, nombre_est) in enumerate([("disco", "Disco"), ("copa", "Copa")]):
        if idx_est > 0:
            filas_peores.append(None)
        clave_assd = f"hough_{clave_est}_assd_px"
        peores = sorted(
            filas,
            key=lambda fila: np.inf if np.isnan(fila[clave_assd]) else fila[clave_assd],
            reverse=True,
        )[:5]
        for fila in peores:
            filas_peores.append([
                nombre_est,
                fila["imagen"],
                f"{fila[f'hough_{clave_est}_dice']:.3f}",
                f"{fila[clave_assd]:.1f} px",
                f"{fila[f'hough_{clave_est}_hd95_px']:.1f} px",
            ])
    imprimirTabla(
        ["Estructura", "Imagen", "Dice", "ASSD", "HD95"],
        filas_peores,
        alineaciones=["<", "<", ">", ">", ">"],
    )

    # 6. Guía de métricas
    imprimirGuiaMetricas(tolerancia_px=tolerancia_px)


def guardarCsv(filas, ruta_csv):
    """Guarda la lista de filas de métricas en un archivo CSV."""
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    with open(ruta_csv, "w", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0].keys()))
        escritor.writeheader()
        escritor.writerows(filas)
    print(f"\nResultados por imagen guardados en: {ruta_csv}")


def main():
    """Lee los argumentos de línea de comandos, evalúa el conjunto elegido y exporta el CSV."""
    parser = argparse.ArgumentParser(description="Evaluación cuantitativa del flujo sobre split.json")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Subconjunto a evaluar (por defecto: dev)")
    parser.add_argument("--mirror", action="store_true", help="Aplicar reflexión horizontal a las imágenes")
    parser.add_argument("--tol", type=float, default=TOLERANCIA_FRONTERA_PX, help="Tolerancia en píxeles para el BF-score")
    argumentos = parser.parse_args()

    with open(RUTA_SPLIT) as archivo:
        ids_imagenes = json.load(archivo)[argumentos.split]

    filas = []
    for indice, id_imagen in enumerate(ids_imagenes, start=1):
        res = evaluarImagen(id_imagen, espejo=argumentos.mirror, tolerancia_px=argumentos.tol)
        filas.append(aplanarFila(res))
        print(
            f"[{indice:02d}/{len(ids_imagenes)}] {id_imagen} | "
            f"Disco Dice: Otsu={res['otsu']['disco']['dice']:.3f}, Hough={res['hough']['disco']['dice']:.3f} | "
            f"ASSD: Otsu={res['otsu']['disco']['assd_px']:.1f}px, Hough={res['hough']['disco']['assd_px']:.1f}px | "
            f"Copa Dice: Otsu={res['otsu']['copa']['dice']:.3f}, Hough={res['hough']['copa']['dice']:.3f}"
        )

    imprimirTablaResumen(filas, argumentos.split, argumentos.tol)

    sufijo_espejo = "_mirror" if argumentos.mirror else ""
    ruta_csv = os.path.join(CARPETA_SALIDA, f"metricas_{argumentos.split}_{ETIQUETA_METODO}{sufijo_espejo}.csv")
    guardarCsv(filas, ruta_csv)


if __name__ == "__main__":
    main()
