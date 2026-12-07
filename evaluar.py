import argparse
import csv
import json
import os
import numpy as np

from auxiliares import cargarImagenYgt
import main_v1 as v1
import main_v2 as v2
from metricas import evaluarLocalizacion, evaluarSegmentacion
from visualizacion import imprimirGuiaMetricas, imprimirSeccion, imprimirTabla

RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"


def evaluarImagen(id_imagen, version="v1", espejo=False, tolerancia_px=v1.TOLERANCIA_FRONTERA_PX):
    """Ejecuta main_v1 (Otsu + Convex Hull + Hough) o main_v2 (Perfiles RGB) sobre una imagen."""
    ruta_img = os.path.join(RUTA_IMAGENES, f"{id_imagen}.jpg")
    _, img_rgb, gt_disco, gt_copa = cargarImagenYgt(ruta_img, v1.CARPETA_MASCARAS, espejo=espejo)

    if version == "v1":
        loc = v1.localizarYrecortarRoi(
            img_rgb, gt_disco, gt_copa, v1.SIGMA_GAUSS, v1.TAM_ROI, v1.SIGMA_FONDO, v1.UMBRAL_FOV,
        )
        otsu = v1.segmentarOtsuDosEtapas(
            loc["roi_r"], loc["roi_g"], loc["roi_b"], v1.TAM_APERTURA, v1.TAM_CIERRE,
            centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
            canal_copa=v1.CANAL_COPA, tam_cierre_vasos=v1.TAM_CIERRE_VASOS,
            quitar_rampa_copa=v1.QUITAR_RAMPA_COPA,
            usar_convex_hull_copa=v1.USAR_CONVEX_HULL_COPA,
            convex_hull_sobre_apertura=v1.CONVEX_HULL_SOBRE_APERTURA,
        )
        usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
        hough = v1.ajustarHough(
            otsu["cierre_r"], otsu["cierre_g"],
            usar_mitad_derecha=usar_mitad_derecha,
            espejo_copa=v1.ESPEJO_COPA,
            usar_hough_centro_copa=v1.USAR_HOUGH_CENTRO_COPA,
            sigma_centro_copa=v1.SIGMA_CENTRO_COPA,
        )
        metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
        metricas_otsu = evaluarSegmentacion(
            otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
            caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
        )
        metricas_final = evaluarSegmentacion(
            hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
            caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
        )
    else:
        loc = v2.localizarYrecortarRoi(
            img_rgb, gt_disco, gt_copa, v2.SIGMA_GAUSS, v2.TAM_ROI, v2.SIGMA_FONDO, v2.UMBRAL_FOV,
        )
        usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
        otsu_disco, hough_disco = v2.segmentarYajustarDisco(
            loc["roi_r"], v2.TAM_APERTURA, v2.TAM_CIERRE,
            centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
            usar_mitad_derecha=usar_mitad_derecha,
        )
        copa_radial = v2.detectarCopaV2(
            loc["roi_rgb"], hough_disco,
            usar_mitad_derecha=usar_mitad_derecha,
            num_radios=v2.NUM_RADIOS_COPA, angulo_max=v2.ANGULO_MAX_RADIOS,
            tam_cierre_1d=v2.TAM_CIERRE_1D_RADIO, fraccion_salto=v2.FRACCION_SALTO_RIM,
        )
        metricas_loc = evaluarLocalizacion(loc["centro"], loc["caja_roi"], gt_disco)
        metricas_otsu = evaluarSegmentacion(
            otsu_disco["cierre_r"], copa_radial["mascara_copa"], gt_disco, gt_copa,
            caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
        )
        metricas_final = evaluarSegmentacion(
            hough_disco["mascara_elip_r"], copa_radial["mascara_copa"], gt_disco, gt_copa,
            caja_roi=loc["caja_roi"], tolerancia_px=tolerancia_px,
        )

    return {
        "imagen": id_imagen,
        "localizacion": metricas_loc,
        "otsu": metricas_otsu,
        "hough": metricas_final,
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


def imprimirTablaResumen(filas, nombre_conjunto, tolerancia_px, version="v1"):
    """Imprime las tablas resumen de localización, segmentación, CDR, peores casos y guía."""
    total = len(filas)
    completos = sum(fila["loc_disco_completo"] for fila in filas)
    err_media, err_desv, err_med = resumirColumna(filas, "loc_error_px")

    # 1. Configuración evaluada
    imprimirSeccion(f"1. CONFIGURACIÓN EVALUADA ({version.upper()}) — split='{nombre_conjunto}' ({total} imágenes)", ancho=118)
    print(f"  * Disco : Gauss FOV (σ={v1.SIGMA_FONDO}) + Otsu R + Apertura ({v1.TAM_APERTURA}px) + limpiarBordes + Cierre ({v1.TAM_CIERRE}px) + comp. principal + Hough mitad limpia")
    if version == "v1":
        print(
            f"  * Copa  : Canal {v1.CANAL_COPA} + Cierre grises ({v1.TAM_CIERRE_VASOS}px) + Quitar rampa ({v1.QUITAR_RAMPA_COPA}) + "
            f"Convex Hull ({v1.USAR_CONVEX_HULL_COPA}) + Hough centro ({v1.USAR_HOUGH_CENTRO_COPA}, σ={v1.SIGMA_CENTRO_COPA}·R)"
        )
    else:
        print(
            f"  * Copa  : Perfiles radiales RGB en mitad limpia ({v2.NUM_RADIOS_COPA} radios ±{v2.ANGULO_MAX_RADIOS}°) + "
            f"Cierre 1D ({v2.TAM_CIERRE_1D_RADIO}) + Salto desde rim ({v2.FRACCION_SALTO_RIM:.2f})"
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
    metodos_copa = [("otsu", "Otsu + Convex Hull"), ("hough", "Hough Elipses")] if version == "v1" else [("hough", "Perfiles RGB (V2)")]
    metodos_disco = [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]

    filas_seg = []
    for idx_est, (clave_est, nombre_est, lista_met) in enumerate([
        ("disco", "Disco", metodos_disco),
        ("copa", "Copa", metodos_copa),
    ]):
        if idx_est > 0:
            filas_seg.append(None)
        for metodo, nombre_metodo in lista_met:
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
    metodos_cdr = [("otsu", "Otsu + Convex Hull"), ("hough", "Hough Elipses")] if version == "v1" else [("hough", "Disco Hough + Copa RGB")]
    filas_cdr = []
    for metodo, nombre_metodo in metodos_cdr:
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

    # 5. Peores casos
    imprimirSeccion("5. 5 PEORES IMÁGENES (POR ASSD)", ancho=118)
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
    """Lee los argumentos de línea de comandos, evalúa la versión elegida y exporta el CSV."""
    parser = argparse.ArgumentParser(description="Evaluación cuantitativa del flujo sobre split.json")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1", help="Versión a evaluar: v1 (Convex Hull) o v2 (Perfiles RGB)")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Subconjunto a evaluar (por defecto: dev)")
    parser.add_argument("--mirror", action="store_true", help="Aplicar reflexión horizontal a las imágenes")
    parser.add_argument("--tol", type=float, default=v1.TOLERANCIA_FRONTERA_PX, help="Tolerancia en píxeles para el BF-score")
    argumentos = parser.parse_args()

    with open(RUTA_SPLIT) as archivo:
        ids_imagenes = json.load(archivo)[argumentos.split]

    filas = []
    for indice, id_imagen in enumerate(ids_imagenes, start=1):
        res = evaluarImagen(id_imagen, version=argumentos.version, espejo=argumentos.mirror, tolerancia_px=argumentos.tol)
        filas.append(aplanarFila(res))
        print(
            f"[{indice:02d}/{len(ids_imagenes)}] {id_imagen} | "
            f"Disco Dice: Hough={res['hough']['disco']['dice']:.3f} | "
            f"Copa Dice: Final={res['hough']['copa']['dice']:.3f} | "
            f"CDR err={res['hough']['cdr']['error_abs_cdr']:.3f}"
        )

    imprimirTablaResumen(filas, argumentos.split, argumentos.tol, version=argumentos.version)

    etiqueta = v1.ETIQUETA_METODO if argumentos.version == "v1" else v2.ETIQUETA_METODO
    sufijo_espejo = "_mirror" if argumentos.mirror else ""
    ruta_csv = os.path.join(v1.CARPETA_SALIDA, f"metricas_{argumentos.split}_{etiqueta}{sufijo_espejo}.csv")
    guardarCsv(filas, ruta_csv)


if __name__ == "__main__":
    main()
