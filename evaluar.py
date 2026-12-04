import argparse
import csv
import json
import os
import numpy as np

from main import (
    CARPETA_MASKS,
    CARPETA_SALIDA,
    METODO_TAG,
    SIGMA_FONDO,
    SIGMA_GAUSS,
    TAM_APERTURA,
    TAM_CIERRE,
    TAM_ROI,
    TOLERANCIA_FRONTERA_PX,
    UMBRAL_FOV,
    ajustarHough,
    cargarImagenYgt,
    localizarYrecortarRoi,
    segmentarOtsuDosEtapas,
)
from metricas import evaluarLocalizacion, evaluarSegmentacion

RUTA_IMAGENES = "./VA_P2_Public_Dataset/Images"
RUTA_SPLIT = "./VA_P2_Public_Dataset/split.json"


def evaluarImagen(img_id, mirror=False, tolerancia_px=TOLERANCIA_FRONTERA_PX):
    """Ejecuta el pipeline completo sobre una imagen y devuelve todas sus métricas."""
    ruta_img = os.path.join(RUTA_IMAGENES, f"{img_id}.jpg")
    _, img_rgb, gt_disco, gt_copa = cargarImagenYgt(ruta_img, CARPETA_MASKS, mirror=mirror)

    loc = localizarYrecortarRoi(img_rgb, gt_disco, gt_copa, SIGMA_GAUSS, TAM_ROI, SIGMA_FONDO, UMBRAL_FOV)
    otsu = segmentarOtsuDosEtapas(
        loc["roi_r"], loc["roi_g"], TAM_APERTURA, TAM_CIERRE,
        centro_roi=loc["centro_roi"], roi_fov=loc["roi_fov"],
    )
    usar_mitad_derecha = loc["centro"][0] < (img_rgb.shape[1] // 2)
    hough = ajustarHough(otsu["cierre_r"], otsu["cierre_g"], usar_mitad_derecha=usar_mitad_derecha)

    m_loc = evaluarLocalizacion(loc["centro"], loc["bbox"], gt_disco)
    m_otsu = evaluarSegmentacion(
        otsu["cierre_r"], otsu["cierre_g"], gt_disco, gt_copa,
        bbox=loc["bbox"], tolerancia_px=tolerancia_px,
    )
    m_hough = evaluarSegmentacion(
        hough["mascara_elip_r"], hough["mascara_elip_g"], gt_disco, gt_copa,
        bbox=loc["bbox"], tolerancia_px=tolerancia_px,
    )

    return {
        "imagen": img_id,
        "localizacion": m_loc,
        "otsu": m_otsu,
        "hough": m_hough,
    }


def aplanarFila(res):
    """Convierte el diccionario de métricas de una imagen en una fila plana para CSV."""
    fila = {
        "imagen": res["imagen"],
        "loc_error_px": res["localizacion"]["error_centroide_px"],
        "loc_cobertura_roi": res["localizacion"]["cobertura_disco_roi"],
        "loc_disco_completo": int(res["localizacion"]["disco_completo_en_roi"]),
        "cdr_gt": res["hough"]["cdr"]["cdr_gt"],
    }
    for metodo in ("otsu", "hough"):
        for est in ("disco", "copa"):
            m = res[metodo][est]
            for clave in ("dice", "iou", "precision", "sensibilidad", "assd_px", "hd_px", "hd95_px", "bf_score"):
                fila[f"{metodo}_{est}_{clave}"] = m[clave]
        c = res[metodo]["cdr"]
        fila[f"{metodo}_cdr_pred"] = c["cdr_pred"]
        fila[f"{metodo}_cdr_error"] = c["error_cdr"]
        fila[f"{metodo}_cdr_abs_error"] = c["error_abs_cdr"]
    return fila


def resumirColumna(filas, clave):
    vals = np.array([f[clave] for f in filas], dtype=np.float64)
    validos = vals[~np.isnan(vals)]
    if validos.size == 0:
        return np.nan, np.nan, np.nan
    return float(np.mean(validos)), float(np.std(validos)), float(np.median(validos))


def imprimirTablaResumen(filas, split_nombre, tolerancia_px):
    n = len(filas)
    completos = sum(f["loc_disco_completo"] for f in filas)
    err_m, err_sd, err_med = resumirColumna(filas, "loc_error_px")

    print("\n" + "=" * 92)
    print(f"EVALUACIÓN CUANTITATIVA — split='{split_nombre}' ({n} imágenes) | tolerancia frontera={tolerancia_px:.0f} px")
    print("=" * 92)
    print(f"Localización ROI: {completos}/{n} ({100 * completos / n:.1f} %) discos 100% contenidos | "
          f"Error centroide: {err_m:.1f} ± {err_sd:.1f} px (mediana {err_med:.1f} px)")

    print("\n--- Segmentación: Media ± Desv. típica (Mediana) ---")
    cabecera = f"{'Estructura / Método':<23} {'Dice':>19} {'IoU':>19} {'ASSD (px)':>19} {'HD95 (px)':>19} {'HD (px)':>19} {f'BF@{tolerancia_px:.0f}px':>19}"
    print(cabecera)
    print("-" * len(cabecera))

    for est, nombre_est in [("disco", "Disco"), ("copa", "Copa")]:
        for metodo, nombre_m in [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]:
            etiqueta = f"{nombre_est} - {nombre_m}"
            d_m, d_s, d_med = resumirColumna(filas, f"{metodo}_{est}_dice")
            i_m, i_s, i_med = resumirColumna(filas, f"{metodo}_{est}_iou")
            a_m, a_s, a_med = resumirColumna(filas, f"{metodo}_{est}_assd_px")
            h95_m, h95_s, h95_med = resumirColumna(filas, f"{metodo}_{est}_hd95_px")
            hd_m, hd_s, hd_med = resumirColumna(filas, f"{metodo}_{est}_hd_px")
            bf_m, bf_s, bf_med = resumirColumna(filas, f"{metodo}_{est}_bf_score")
            print(
                f"{etiqueta:<23} "
                f"{d_m:.3f}±{d_s:.3f}({d_med:.3f}) "
                f"{i_m:.3f}±{i_s:.3f}({i_med:.3f}) "
                f"{a_m:5.1f}±{a_s:4.1f}({a_med:4.1f}) "
                f"{h95_m:5.1f}±{h95_s:4.1f}({h95_med:4.1f}) "
                f"{hd_m:5.1f}±{hd_s:4.1f}({hd_med:4.1f}) "
                f"{bf_m:.3f}±{bf_s:.3f}({bf_med:.3f})"
            )

    print("\n--- CDR (Ratio Copa-Disco vertical) ---")
    for metodo, nombre_m in [("otsu", "Otsu (cierre)"), ("hough", "Hough Elipses")]:
        mae_m, mae_s, mae_med = resumirColumna(filas, f"{metodo}_cdr_abs_error")
        sesgo_m, _, _ = resumirColumna(filas, f"{metodo}_cdr_error")
        print(f"  {nombre_m:<15} -> MAE: {mae_m:.4f} ± {mae_s:.4f} (mediana {mae_med:.4f}) | Sesgo medio: {sesgo_m:+.4f}")

    # Mostrar los 5 peores casos en Hough (por ASSD; máscaras vacías con NaN van primero)
    print("\n--- 5 peores imágenes en Hough Elipses (por ASSD de Disco y Copa) ---")
    for est, nombre_est in [("disco", "Disco"), ("copa", "Copa")]:
        clave_assd = f"hough_{est}_assd_px"
        orden = sorted(
            filas,
            key=lambda f: np.inf if np.isnan(f[clave_assd]) else f[clave_assd],
            reverse=True,
        )[:5]
        resumen = ", ".join(
            f"{f['imagen']} (Dice={f[f'hough_{est}_dice']:.3f}, ASSD={f[clave_assd]:.1f}px, HD95={f[f'hough_{est}_hd95_px']:.1f}px)"
            for f in orden
        )
        print(f"  {nombre_est}: {resumen}")


def guardarCsv(filas, ruta_csv):
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    with open(ruta_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        writer.writeheader()
        writer.writerows(filas)
    print(f"\nResultados por imagen guardados en: {ruta_csv}")


def main():
    parser = argparse.ArgumentParser(description="Evaluación cuantitativa del pipeline sobre split.json")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="Subconjunto a evaluar (por defecto: dev)")
    parser.add_argument("--mirror", action="store_true", help="Aplicar reflexión horizontal a las imágenes")
    parser.add_argument("--tol", type=float, default=TOLERANCIA_FRONTERA_PX, help="Tolerancia en píxeles para el BF-score")
    args = parser.parse_args()

    with open(RUTA_SPLIT) as f:
        ids = json.load(f)[args.split]

    filas = []
    for idx, img_id in enumerate(ids, start=1):
        res = evaluarImagen(img_id, mirror=args.mirror, tolerancia_px=args.tol)
        filas.append(aplanarFila(res))
        print(f"[{idx:02d}/{len(ids)}] {img_id} | "
              f"Disco Dice: Otsu={res['otsu']['disco']['dice']:.3f}, Hough={res['hough']['disco']['dice']:.3f} | "
              f"ASSD: Otsu={res['otsu']['disco']['assd_px']:.1f}px, Hough={res['hough']['disco']['assd_px']:.1f}px | "
              f"Copa Dice: Otsu={res['otsu']['copa']['dice']:.3f}, Hough={res['hough']['copa']['dice']:.3f}")

    imprimirTablaResumen(filas, args.split, args.tol)

    sufijo_mirror = "_mirror" if args.mirror else ""
    ruta_csv = os.path.join(CARPETA_SALIDA, f"metricas_{args.split}_{METODO_TAG}{sufijo_mirror}.csv")
    guardarCsv(filas, ruta_csv)


if __name__ == "__main__":
    main()
