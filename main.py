"""
Flujo minimalista de clasificación de imágenes ráster y detección de daños forestales.

Soporta imágenes reales de Sentinel-2 (GeoTIFF multibanda, archivos .zip o carpetas .SAFE
de Copernicus Dataspace colocados en la carpeta `datos/`), con escena de referencia en
Santa Cruz, Bolivia. Genera un visor web HTML estático autocontenido a pantalla completa.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CARPETA_DATOS = Path("datos")

NOMBRES_CLASES = {
    0: "Suelo / Otros",
    1: "Bosque Dañado / Deforestación",
    2: "Bosque Sano",
}

# Escala de grises técnicos de alto contraste para mapas temáticos
PALETA_CLASES_GRISES = {
    0: (24, 24, 24),     # #181818 - Suelo / Otros
    1: (125, 125, 125),  # #7D7D7D - Bosque Dañado
    2: (232, 232, 232),  # #E8E8E8 - Bosque Sano
}


def _generar_escena_santa_cruz(ruta_tif: Path, ancho: int = 512, alto: int = 512) -> np.ndarray:
    """
    Genera un GeoTIFF multibanda de respaldo georreferenciado en Santa Cruz, Bolivia
    (UTM Zona 20S, EPSG:32720) simulando bosque chiquitano, claros y bosque degradado.
    """
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:alto, 0:ancho]
    nx = xx / float(ancho)
    ny = yy / float(alto)

    etiquetas = np.full((alto, ancho), 2, dtype=np.int32)

    # Zonas de bosque estresado / degradado (clase 1)
    borde = 0.03 * np.sin(nx * 20.0) * np.cos(ny * 16.0)
    faja_dano = (nx > 0.15) & (nx < 0.85) & (np.abs(ny - (0.48 + borde)) < 0.12)
    halo_parcelas = ((nx > 0.20) & (nx < 0.50) & (ny > 0.16) & (ny < 0.42))
    etiquetas[faja_dano | halo_parcelas] = 1

    # Parcelas desmontadas / suelo desnudo y camino (clase 0)
    parcela_1 = (nx > 0.24) & (nx < 0.46) & (ny > 0.20) & (ny < 0.38)
    parcela_2 = (nx > 0.56) & (nx < 0.82) & (ny > 0.56) & (ny < 0.78)
    camino = np.abs(ny - (0.82 - 0.52 * nx + 0.015 * np.sin(nx * 14.0))) < 0.012
    etiquetas[parcela_1 | parcela_2 | camino] = 0

    textura = (
        0.022 * np.sin(xx * 0.15) * np.cos(yy * 0.12)
        + rng.normal(0.0, 0.024, size=(alto, ancho))
    )
    perfiles = {
        0: (0.25, 0.21, 0.17, 0.23),
        1: (0.15, 0.15, 0.11, 0.29),
        2: (0.06, 0.12, 0.07, 0.48),
    }

    bandas = np.zeros((4, alto, ancho), dtype=np.float32)
    for clase_id, valores in perfiles.items():
        mascara = etiquetas == clase_id
        for idx_banda, media in enumerate(valores):
            ruido = rng.normal(0.0, 0.030, size=(alto, ancho))
            bandas[idx_banda, mascara] = np.clip(media + textura[mascara] + ruido[mascara], 0.01, 0.98)

    ruta_tif.parent.mkdir(parents=True, exist_ok=True)
    # Coordenadas UTM Zona 20S (región Santa Cruz / Chiquitanía, Bolivia)
    transform = from_origin(560000.0, 8080000.0, 20.0, 20.0)
    perfil = {
        "driver": "GTiff",
        "height": alto,
        "width": ancho,
        "count": 4,
        "dtype": "float32",
        "crs": "EPSG:32720",
        "transform": transform,
        "nodata": -9999.0,
    }
    with rasterio.open(ruta_tif, "w", **perfil) as dst:
        dst.write(bandas)
        dst.set_band_description(1, "Red")
        dst.set_band_description(2, "Green")
        dst.set_band_description(3, "Blue")
        dst.set_band_description(4, "NIR")

    return etiquetas


def _buscar_entrada_en_datos(carpeta: Path = CARPETA_DATOS) -> Path | None:
    """Busca el archivo o carpeta Sentinel-2 / GeoTIFF más reciente en `datos/`."""
    carpeta.mkdir(parents=True, exist_ok=True)
    candidatos: list[Path] = []
    for patron in ("*.tif", "*.tiff", "*.TIF", "*.TIFF", "*.zip", "*.ZIP"):
        candidatos.extend(carpeta.glob(patron))
    for item in carpeta.iterdir():
        if item.is_dir() and item.name.endswith(".SAFE"):
            candidatos.append(item)

    if not candidatos:
        return None
    candidatos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidatos[0]


def _resolver_indices_bandas(
    count: int,
    descriptions: tuple[str | None, ...],
    orden: str = "auto",
) -> tuple[int, int, int, int]:
    """Determina los índices (1-based) de Red, Green, Blue y NIR."""
    if orden == "rgb_nir":
        return (1, 2, 3, 4)
    if orden == "bgr_nir":
        return (3, 2, 1, 4)

    desc_norm = [(d or "").strip().lower() for d in descriptions]

    def _buscar(*claves: str) -> int | None:
        for idx, texto in enumerate(desc_norm, start=1):
            for clave in claves:
                if clave == texto or f" {clave}" in f" {texto}" or texto.startswith(clave):
                    return idx
        return None

    idx_r = _buscar("red", "b04", "b4")
    idx_g = _buscar("green", "b03", "b3")
    idx_b = _buscar("blue", "b02", "b2")
    idx_n = _buscar("nir", "b08", "b8")
    if all(v is not None for v in (idx_r, idx_g, idx_b, idx_n)):
        return (idx_r, idx_g, idx_b, idx_n)  # type: ignore[return-value]

    # Producto Sentinel-2 completo de 12 o 13 bandas (L2A/L1C)
    if count >= 12:
        return (4, 3, 2, 8)

    # Por defecto para GeoTIFF de 4 bandas sin descripción: [Red, Green, Blue, NIR]
    return (1, 2, 3, 4)


def _leer_sentinel_safe_o_zip(
    ruta: Path,
    max_lado: int = 1200,
) -> tuple[np.ndarray, dict[str, Any], str, tuple[float, float], tuple[float, float, float, float] | None]:
    """Lee bandas B04 (R), B03 (G), B02 (B) y B08 (NIR) desde un .SAFE o .zip de Copernicus."""
    bandas_req = ("B04", "B03", "B02", "B08")
    uris: dict[str, str] = {}

    if ruta.is_dir():
        jp2s = list(ruta.rglob("*.jp2"))
        for b in bandas_req:
            coincidencias_10m = [p for p in jp2s if f"_{b}_10m.jp2" in p.name]
            coincidencias = coincidencias_10m or [p for p in jp2s if f"_{b}." in p.name or p.name.startswith(b)]
            if not coincidencias:
                raise FileNotFoundError(f"No se encontró la banda {b} (.jp2) dentro de {ruta}.")
            uris[b] = str(coincidencias[0])
    else:
        with zipfile.ZipFile(ruta, "r") as zf:
            nombres = [n for n in zf.namelist() if n.lower().endswith(".jp2")]
            for b in bandas_req:
                c10 = [n for n in nombres if f"_{b}_10m.jp2" in n]
                c_any = c10 or [n for n in nombres if f"_{b}." in n]
                if not c_any:
                    raise FileNotFoundError(f"No se encontró la banda {b} (.jp2) dentro de {ruta.name}.")
                uris[b] = f"/vsizip/{ruta.resolve().as_posix()}/{c_any[0]}"

    with rasterio.open(uris["B04"]) as ref:
        escala = min(1.0, max_lado / float(max(ref.height, ref.width)))
        alto = max(1, int(round(ref.height * escala)))
        ancho = max(1, int(round(ref.width * escala)))
        perfil = dict(ref.profile)
        crs = str(ref.crs) if ref.crs else "Sin CRS"
        res = (ref.res[0] / escala, ref.res[1] / escala)
        bounds_wgs84 = (
            transform_bounds(ref.crs, "EPSG:4326", *ref.bounds)
            if ref.crs
            else None
        )

    capas = []
    for b in bandas_req:
        with rasterio.open(uris[b]) as src:
            arr = src.read(
                1,
                out_shape=(alto, ancho),
                resampling=Resampling.bilinear,
            ).astype(np.float32)
            capas.append(arr)

    return np.stack(capas, axis=0), perfil, crs, res, bounds_wgs84


def _normalizar_reflectancia(r: np.ndarray, g: np.ndarray, b: np.ndarray, nir: np.ndarray, mascara: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Escala valores enteros (8-bit o Sentinel-2 10000) al rango [0.0, 1.0]."""
    if not np.any(mascara):
        return r, g, b, nir
    p99 = float(np.nanpercentile(np.concatenate([r[mascara], g[mascara], b[mascara], nir[mascara]]), 99))
    factor = 1.0
    if p99 > 255.0:
        factor = 10000.0
    elif p99 > 1.5:
        factor = 255.0

    if factor > 1.0:
        r = np.clip(r / factor, 0.0, 1.0)
        g = np.clip(g / factor, 0.0, 1.0)
        b = np.clip(b / factor, 0.0, 1.0)
        nir = np.clip(nir / factor, 0.0, 1.0)
    return r, g, b, nir


def cargar_o_generar_raster(
    ruta_tif: str | Path | None = None,
    max_lado: int = 2000,
    orden_bandas: str = "auto",
) -> dict[str, Any]:
    """
    Carga un GeoTIFF o producto Sentinel-2 (.zip/.SAFE) desde `datos/` o la ruta
    indicada; si no existe ningún archivo, genera un GeoTIFF sintético de Santa Cruz.

    Parámetros:
        ruta_tif: Ruta al archivo/carpeta de entrada. Si es None, busca en `datos/`.
        max_lado: Dimensión máxima (en píxeles) para remuestreo automático seguro.
        orden_bandas: 'auto', 'rgb_nir' o 'bgr_nir'.
    """
    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)
    ruta_objetivo: Path | None = Path(ruta_tif) if ruta_tif else _buscar_entrada_en_datos(CARPETA_DATOS)

    es_sintetico = False
    etiquetas_ref = None

    if ruta_objetivo is None or not ruta_objetivo.exists():
        ruta_objetivo = ruta_objetivo or (CARPETA_DATOS / "santa_cruz_demo.tif")
        etiquetas_ref = _generar_escena_santa_cruz(ruta_objetivo)
        es_sintetico = True

    sufijo = ruta_objetivo.suffix.lower()
    if ruta_objetivo.is_dir() or sufijo == ".zip":
        cubo, perfil, crs, resolucion, bounds_wgs84 = _leer_sentinel_safe_o_zip(ruta_objetivo, max_lado=max_lado)
        r, g, b, nir = cubo[0], cubo[1], cubo[2], cubo[3]
        nodata = 0.0
    else:
        with rasterio.open(ruta_objetivo) as src:
            if src.count < 4:
                raise ValueError(
                    f"El ráster requiere al menos 4 bandas (Red, Green, Blue, NIR); "
                    f"se encontraron {src.count}."
                )
            escala = min(1.0, max_lado / float(max(src.height, src.width)))
            alto = max(1, int(round(src.height * escala)))
            ancho = max(1, int(round(src.width * escala)))
            indices_b = _resolver_indices_bandas(src.count, src.descriptions, orden=orden_bandas)
            datos_crudos = src.read(
                list(indices_b),
                out_shape=(4, alto, ancho),
                resampling=Resampling.bilinear,
            ).astype(np.float32)
            perfil = dict(src.profile)
            nodata = src.nodata
            crs = str(src.crs) if src.crs else "Sin CRS"
            resolucion = (src.res[0] / escala, src.res[1] / escala)
            bounds_wgs84 = (
                transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                if src.crs
                else None
            )
            r, g, b, nir = datos_crudos[0], datos_crudos[1], datos_crudos[2], datos_crudos[3]

    mascara_valida = np.isfinite(r) & np.isfinite(g) & np.isfinite(b) & np.isfinite(nir)
    if nodata is not None:
        mascara_valida &= ~((r == nodata) & (g == nodata) & (b == nodata) & (nir == nodata))
    # En productos Sentinel-2, píxeles totalmente en 0 suelen corresponder a borde sin datos
    mascara_valida &= (r + g + b + nir) > 0.0

    r, g, b, nir = _normalizar_reflectancia(r, g, b, nir, mascara_valida)

    centro_geo = None
    if bounds_wgs84 is not None:
        lon_c = 0.5 * (bounds_wgs84[0] + bounds_wgs84[2])
        lat_c = 0.5 * (bounds_wgs84[1] + bounds_wgs84[3])
        centro_geo = (round(float(lat_c), 4), round(float(lon_c), 4))

    return {
        "bandas": {"R": r, "G": g, "B": b, "NIR": nir},
        "mascara_valida": mascara_valida,
        "alto": int(r.shape[0]),
        "ancho": int(r.shape[1]),
        "crs": crs,
        "resolucion": resolucion,
        "centro_geo": centro_geo,
        "bounds_wgs84": bounds_wgs84,
        "perfil": perfil,
        "ruta": str(ruta_objetivo.resolve()),
        "es_sintetico": es_sintetico,
        "etiquetas_referencia": etiquetas_ref,
    }


def calcular_indices(bandas: dict[str, np.ndarray] | dict[str, Any]) -> dict[str, Any]:
    """
    Calcula NDVI y la diferencia espectral básica (NIR - Red) sobre las bandas.
    """
    if "bandas" in bandas:
        mascara_valida = bandas["mascara_valida"]
        mapa_bandas = bandas["bandas"]
    else:
        mapa_bandas = bandas
        mascara_valida = (
            np.isfinite(mapa_bandas["R"])
            & np.isfinite(mapa_bandas["G"])
            & np.isfinite(mapa_bandas["B"])
            & np.isfinite(mapa_bandas["NIR"])
        )

    r = mapa_bandas["R"].astype(np.float32)
    g = mapa_bandas["G"].astype(np.float32)
    b = mapa_bandas["B"].astype(np.float32)
    nir = mapa_bandas["NIR"].astype(np.float32)

    eps = 1e-8
    ndvi = np.zeros_like(r, dtype=np.float32)
    ndvi[mascara_valida] = np.clip(
        (nir[mascara_valida] - r[mascara_valida])
        / (nir[mascara_valida] + r[mascara_valida] + eps),
        -1.0,
        1.0,
    )

    diferencia_espectral = np.zeros_like(r, dtype=np.float32)
    diferencia_espectral[mascara_valida] = nir[mascara_valida] - r[mascara_valida]

    caracteristicas = np.stack([r, g, b, nir, ndvi, diferencia_espectral], axis=-1)

    return {
        "ndvi": ndvi,
        "diferencia_espectral": diferencia_espectral,
        "mascara_valida": mascara_valida,
        "caracteristicas": caracteristicas,
        "nombres_caracteristicas": ["Red", "Green", "Blue", "NIR", "NDVI", "Dif. Espectral"],
    }


def clasificacion_no_supervisada(datos: dict[str, Any], n_clusters: int = 3) -> dict[str, Any]:
    """
    Aplica K-Means sobre los píxeles válidos (ajustado con submuestra para rapidez
    en escenas grandes) y ordena los clústeres de menor a mayor NDVI medio.
    """
    mascara = datos["mascara_valida"]
    caracteristicas = datos["caracteristicas"]
    ndvi = datos["ndvi"]

    x_valido = caracteristicas[mascara]
    escalador = StandardScaler()
    x_escalado = escalador.fit_transform(x_valido)

    # Submuestra estratificada para acelerar K-Means en imágenes Sentinel-2 de alta resolución
    if len(x_escalado) > 80000:
        rng = np.random.default_rng(42)
        idx_fit = rng.choice(len(x_escalado), size=80000, replace=False)
        modelo = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        modelo.fit(x_escalado[idx_fit])
        etiquetas_crudo = modelo.predict(x_escalado)
    else:
        modelo = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        etiquetas_crudo = modelo.fit_predict(x_escalado)

    ndvi_valido = ndvi[mascara]
    orden = sorted(
        range(n_clusters),
        key=lambda c: float(np.mean(ndvi_valido[etiquetas_crudo == c])) if np.any(etiquetas_crudo == c) else -1.0,
    )
    mapeo = {viejo: nuevo for nuevo, viejo in enumerate(orden)}
    etiquetas_ordenadas = np.vectorize(mapeo.get)(etiquetas_crudo)

    mapa = np.full(mascara.shape, -1, dtype=np.int32)
    mapa[mascara] = etiquetas_ordenadas

    total_validos = int(np.sum(mascara))
    estadisticas = []
    for cid in range(n_clusters):
        sel = etiquetas_ordenadas == cid
        conteo = int(np.sum(sel))
        estadisticas.append({
            "id": cid,
            "etiqueta": NOMBRES_CLASES.get(cid, f"Clúster {cid}"),
            "pixeles": conteo,
            "porcentaje": round(100.0 * conteo / max(total_validos, 1), 2),
            "ndvi_medio": round(float(np.mean(ndvi_valido[sel])), 4) if conteo > 0 else 0.0,
        })

    return {
        "mapa": mapa,
        "n_clusters": n_clusters,
        "estadisticas": estadisticas,
        "inercia": round(float(modelo.inertia_), 2),
    }


def _preparar_muestras_entrenamiento(
    datos: dict[str, Any],
    muestras_entrenamiento: Any,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Normaliza distintos formatos de muestras de entrenamiento a pares (X, y)."""
    caracteristicas = datos["caracteristicas"]
    mascara_valida = datos["mascara_valida"]

    if isinstance(muestras_entrenamiento, np.ndarray):
        sel = (muestras_entrenamiento >= 0) & mascara_valida
        return caracteristicas[sel], muestras_entrenamiento[sel].astype(np.int32), "Muestras de referencia etiquetadas"

    if isinstance(muestras_entrenamiento, dict) and "X" in muestras_entrenamiento and "y" in muestras_entrenamiento:
        return (
            np.asarray(muestras_entrenamiento["X"], dtype=np.float32),
            np.asarray(muestras_entrenamiento["y"], dtype=np.int32),
            muestras_entrenamiento.get("origen", "Muestras externas"),
        )

    if isinstance(muestras_entrenamiento, tuple) and len(muestras_entrenamiento) == 2:
        return (
            np.asarray(muestras_entrenamiento[0], dtype=np.float32),
            np.asarray(muestras_entrenamiento[1], dtype=np.int32),
            "Muestras externas",
        )

    raise ValueError("Formato no soportado para muestras_entrenamiento.")


def muestrear_etiquetas(etiquetas: np.ndarray, max_por_clase: int = 800) -> np.ndarray:
    """Extrae una muestra estratificada de píxeles etiquetados desde una máscara 2D."""
    rng = np.random.default_rng(42)
    muestra = np.full(etiquetas.shape, -1, dtype=np.int32)
    for clase_id in np.unique(etiquetas):
        if clase_id < 0:
            continue
        coords = np.argwhere(etiquetas == clase_id)
        n_sel = min(len(coords), max_por_clase)
        idx = rng.choice(len(coords), size=n_sel, replace=False)
        elegidos = coords[idx]
        muestra[elegidos[:, 0], elegidos[:, 1]] = clase_id
    return muestra


def generar_muestras_desde_ndvi(datos: dict[str, Any], max_por_clase: int = 1200) -> np.ndarray:
    """
    Genera muestras de entrenamiento estratificadas por cuantiles/umbrales de NDVI
    cuando se carga una imagen satelital externa sin polígonos de campo previos.
    """
    ndvi = datos["ndvi"]
    mascara = datos["mascara_valida"]
    rng = np.random.default_rng(42)

    mascara_muestras = np.full(ndvi.shape, -1, dtype=np.int32)
    valid_ndvi = ndvi[mascara]
    q_bajo, q_alto = np.quantile(valid_ndvi, [0.25, 0.58])
    umbral_suelo = min(float(q_bajo), 0.28)
    umbral_sano = max(float(q_alto), 0.52)
    if umbral_sano <= umbral_suelo:
        umbral_suelo, umbral_sano = float(q_bajo), float(q_alto)

    candidatos = {
        0: np.argwhere(mascara & (ndvi <= umbral_suelo)),
        1: np.argwhere(mascara & (ndvi > umbral_suelo) & (ndvi <= umbral_sano)),
        2: np.argwhere(mascara & (ndvi > umbral_sano)),
    }

    for clase_id, coords in candidatos.items():
        if len(coords) == 0:
            continue
        n_sel = min(len(coords), max_por_clase)
        idx = rng.choice(len(coords), size=n_sel, replace=False)
        elegidos = coords[idx]
        mascara_muestras[elegidos[:, 0], elegidos[:, 1]] = clase_id

    return mascara_muestras


def clasificacion_supervisada(
    datos: dict[str, Any],
    muestras_entrenamiento: Any,
) -> dict[str, Any]:
    """
    Entrena un Random Forest con muestras etiquetadas, calcula exactitud y matriz
    de confusión sobre el conjunto de prueba y clasifica toda la escena.
    """
    x_muestras, y_muestras, origen_muestras = _preparar_muestras_entrenamiento(
        datos, muestras_entrenamiento
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x_muestras,
        y_muestras,
        test_size=0.3,
        random_state=42,
        stratify=y_muestras,
    )

    modelo = RandomForestClassifier(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    modelo.fit(x_train, y_train)

    y_pred_test = modelo.predict(x_test)
    exactitud = float(accuracy_score(y_test, y_pred_test))
    clases_presentes = sorted(np.unique(y_muestras).tolist())
    matriz_conf = confusion_matrix(y_test, y_pred_test, labels=clases_presentes)
    reporte = classification_report(
        y_test,
        y_pred_test,
        labels=clases_presentes,
        output_dict=True,
        zero_division=0,
    )

    mascara = datos["mascara_valida"]
    mapa = np.full(mascara.shape, -1, dtype=np.int32)
    mapa[mascara] = modelo.predict(datos["caracteristicas"][mascara])

    total_validos = int(np.sum(mascara))
    estadisticas = []
    for cid in clases_presentes:
        conteo = int(np.sum(mapa == cid))
        rep_clase = reporte.get(str(cid), {})
        estadisticas.append({
            "id": cid,
            "etiqueta": NOMBRES_CLASES.get(cid, f"Clase {cid}"),
            "pixeles": conteo,
            "porcentaje": round(100.0 * conteo / max(total_validos, 1), 2),
            "precision": round(float(rep_clase.get("precision", 0.0)), 4),
            "recall": round(float(rep_clase.get("recall", 0.0)), 4),
            "f1": round(float(rep_clase.get("f1-score", 0.0)), 4),
        })

    nombres_feat = datos.get("nombres_caracteristicas", [f"Var {i}" for i in range(x_muestras.shape[1])])
    importancias = [
        {"nombre": nombre, "valor": round(float(imp), 4)}
        for nombre, imp in zip(nombres_feat, modelo.feature_importances_)
    ]
    importancias.sort(key=lambda item: item["valor"], reverse=True)

    return {
        "mapa": mapa,
        "exactitud": round(exactitud, 4),
        "matriz_confusion": matriz_conf.tolist(),
        "clases": clases_presentes,
        "estadisticas": estadisticas,
        "importancias": importancias,
        "n_entrenamiento": int(len(y_train)),
        "n_prueba": int(len(y_test)),
        "origen_muestras": origen_muestras,
    }


def _estirar_percentil(banda: np.ndarray, mascara: np.ndarray, p_min: float = 2.0, p_max: float = 98.0) -> np.ndarray:
    """Aplica estiramiento lineal por percentiles para visualización de alto contraste."""
    valores = banda[mascara]
    if valores.size == 0:
        return np.zeros_like(banda, dtype=np.uint8)
    lo, hi = np.percentile(valores, [p_min, p_max])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((banda - lo) / (hi - lo), 0.0, 1.0)
    norm[~mascara] = 0.0
    return (norm * 255.0).astype(np.uint8)


def _array_a_png_base64(arr: np.ndarray) -> str:
    """Codifica un array uint8 a cadena PNG en base64."""
    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _renderizar_mapa_clases(mapa: np.ndarray) -> str:
    """Renderiza un mapa categórico en escala de grises técnicos de alto contraste."""
    alto, ancho = mapa.shape
    rgb = np.full((alto, ancho, 3), 255, dtype=np.uint8)
    for clase_id, tono in PALETA_CLASES_GRISES.items():
        rgb[mapa == clase_id] = tono
    return _array_a_png_base64(rgb)


def _renderizar_mapa_continuo(arr: np.ndarray, mascara: np.ndarray, v_min: float, v_max: float) -> str:
    """Renderiza un índice continuo en escala de grises técnicos [0..255]."""
    norm = np.clip((arr - v_min) / max(v_max - v_min, 1e-6), 0.0, 1.0)
    grises = np.zeros(arr.shape, dtype=np.uint8)
    grises[mascara] = (norm[mascara] * 255.0).astype(np.uint8)
    return _array_a_png_base64(grises)


def _construir_tabla_confusion(matriz: list[list[int]], clases: list[int]) -> str:
    """Construye la tabla HTML de la matriz de confusión."""
    encabezados = "".join(
        f"<th>Pred. {cid}<br><span class='sub'>{html.escape(NOMBRES_CLASES.get(cid, str(cid)))}</span></th>"
        for cid in clases
    )
    filas = []
    for idx_real, fila in enumerate(matriz):
        cid_real = clases[idx_real]
        celdas = []
        for idx_pred, valor in enumerate(fila):
            clase_css = " class='diag'" if idx_real == idx_pred else ""
            celdas.append(f"<td{clase_css}>{valor}</td>")
        filas.append(
            f"<tr><th>Real {cid_real} <span class='sub'>({html.escape(NOMBRES_CLASES.get(cid_real, str(cid_real)))})</span></th>"
            + "".join(celdas)
            + "</tr>"
        )
    return (
        "<table class='tabla-tecnica'>"
        f"<thead><tr><th>Real \\ Predicción</th>{encabezados}</tr></thead>"
        f"<tbody>{''.join(filas)}</tbody>"
        "</table>"
    )


def generar_visor_html(
    resultados: dict[str, Any],
    ruta_salida: str | Path = "visor_forestal.html",
    abrir_navegador: bool = True,
) -> Path:
    """
    Compila todos los mapas generados y métricas en un único HTML autocontenido
    donde el mapa ocupa el 100% de la pantalla y las opciones viven en un menú
    flotante compacto (blanco, negro y grises técnicos).
    """
    raster = resultados["raster"]
    indices = resultados["indices"]
    kmeans = resultados["kmeans"]
    rf = resultados["random_forest"]

    bandas = raster["bandas"]
    mascara = raster["mascara_valida"]

    falso_color = np.stack([
        _estirar_percentil(bandas["NIR"], mascara),
        _estirar_percentil(bandas["R"], mascara),
        _estirar_percentil(bandas["G"], mascara),
    ], axis=-1)
    rgb_natural = np.stack([
        _estirar_percentil(bandas["R"], mascara),
        _estirar_percentil(bandas["G"], mascara),
        _estirar_percentil(bandas["B"], mascara),
    ], axis=-1)
    nir_grises = _estirar_percentil(bandas["NIR"], mascara)

    img_falso_color = _array_a_png_base64(falso_color)
    img_rgb = _array_a_png_base64(rgb_natural)
    img_nir_grises = _array_a_png_base64(nir_grises)

    ndvi = indices["ndvi"]
    dif_esp = indices["diferencia_espectral"]
    img_ndvi = _renderizar_mapa_continuo(ndvi, mascara, -0.1, 0.85)
    dif_min = float(np.percentile(dif_esp[mascara], 2))
    dif_max = float(np.percentile(dif_esp[mascara], 98))
    img_dif_esp = _renderizar_mapa_continuo(dif_esp, mascara, dif_min, dif_max)

    img_kmeans = _renderizar_mapa_clases(kmeans["mapa"])
    img_rf = _renderizar_mapa_clases(rf["mapa"])

    ndvi_vals = ndvi[mascara]
    ndvi_min = round(float(np.min(ndvi_vals)), 3)
    ndvi_med = round(float(np.mean(ndvi_vals)), 3)
    ndvi_max = round(float(np.max(ndvi_vals)), 3)

    leyenda_kmeans_items = "".join(
        f"<div class='ley-fila'>"
        f"<span><i class='muestra' style='background:rgb{PALETA_CLASES_GRISES.get(item['id'], (128,128,128))}'></i>{html.escape(item['etiqueta'])}</span>"
        f"<strong>{item['porcentaje']:.1f}%</strong>"
        f"</div>"
        for item in kmeans["estadisticas"]
    )
    leyenda_rf_items = "".join(
        f"<div class='ley-fila'>"
        f"<span><i class='muestra' style='background:rgb{PALETA_CLASES_GRISES.get(item['id'], (128,128,128))}'></i>{html.escape(item['etiqueta'])}</span>"
        f"<strong>{item['porcentaje']:.1f}%</strong>"
        f"</div>"
        for item in rf["estadisticas"]
    )

    filas_kmeans = "".join(
        f"<tr>"
        f"<td><i class='muestra' style='background:rgb{PALETA_CLASES_GRISES.get(item['id'], (128,128,128))}'></i>{item['id']}</td>"
        f"<td>{html.escape(item['etiqueta'])}</td>"
        f"<td>{item['pixeles']:,}</td>"
        f"<td>{item['porcentaje']:.2f}%</td>"
        f"<td>{item['ndvi_medio']:.4f}</td>"
        f"</tr>"
        for item in kmeans["estadisticas"]
    )
    filas_rf = "".join(
        f"<tr>"
        f"<td><i class='muestra' style='background:rgb{PALETA_CLASES_GRISES.get(item['id'], (128,128,128))}'></i>{item['id']}</td>"
        f"<td>{html.escape(item['etiqueta'])}</td>"
        f"<td>{item['pixeles']:,}</td>"
        f"<td>{item['porcentaje']:.2f}%</td>"
        f"<td>{item['precision']:.3f}</td>"
        f"<td>{item['recall']:.3f}</td>"
        f"<td>{item['f1']:.3f}</td>"
        f"</tr>"
        for item in rf["estadisticas"]
    )
    barras_importancia = "".join(
        f"<div class='barra-item'>"
        f"<div class='barra-etiqueta'><span>{html.escape(imp['nombre'])}</span><span>{imp['valor'] * 100:.1f}%</span></div>"
        f"<div class='barra-pista'><div class='barra-relleno' style='width:{min(imp['valor'] * 100.0, 100.0):.1f}%'></div></div>"
        f"</div>"
        for imp in rf["importancias"]
    )
    tabla_confusion = _construir_tabla_confusion(rf["matriz_confusion"], rf["clases"])

    archivo_nombre = html.escape(Path(raster["ruta"]).name)
    origen_txt = "Demo Santa Cruz" if raster["es_sintetico"] else "GeoTIFF / Sentinel-2"
    coord_txt = (
        f"{raster['centro_geo'][0]}°, {raster['centro_geo'][1]}°"
        if raster["centro_geo"]
        else "Sin georref."
    )

    html_contenido = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Visor Forestal // {archivo_nombre}</title>
<style>
  :root {{
    --bg: #FFFFFF;
    --panel: #F4F4F4;
    --border: #000000;
    --muted: #CCCCCC;
    --text: #000000;
    --sub: #222222;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
  }}

  /* Lienzo del mapa a pantalla completa */
  #escenario {{
    position: fixed;
    inset: 0;
    background: var(--panel);
    overflow: hidden;
    cursor: grab;
    user-select: none;
  }}
  #escenario.arrastrando {{ cursor: grabbing; }}
  #capa-mapa {{
    position: absolute;
    top: 0;
    left: 0;
    transform-origin: 0 0;
    will-change: transform;
  }}
  #mapa-img {{
    display: block;
    max-width: none;
    image-rendering: pixelated;
    border: 1px solid var(--border);
    background: var(--bg);
  }}

  /* Menú flotante compacto */
  #menu-flotante {{
    position: fixed;
    top: 12px;
    left: 12px;
    width: 248px;
    background: var(--bg);
    border: 1px solid var(--border);
    z-index: 20;
  }}
  .menu-cabecera {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 10px;
    background: var(--border);
    color: var(--bg);
    font-weight: 700;
    font-size: 11px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  .btn-icono {{
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--bg);
    padding: 1px 6px;
    font-family: inherit;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
  }}
  #menu-cuerpo {{
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  #menu-flotante.colapsado #menu-cuerpo {{ display: none; }}
  .meta-mini {{
    font-size: 10px;
    color: var(--sub);
    border-bottom: 1px solid var(--muted);
    padding-bottom: 6px;
    margin-bottom: 2px;
    line-height: 1.4;
  }}
  .menu-btn {{
    width: 100%;
    text-align: left;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 8px;
    font-family: inherit;
    font-size: 11px;
    cursor: pointer;
  }}
  .menu-btn:hover {{ background: var(--panel); }}
  .menu-btn.activo {{
    background: var(--border);
    color: var(--bg);
    font-weight: 700;
  }}
  .sub-grupo {{
    display: none;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px;
    margin-top: 2px;
    padding-top: 5px;
    border-top: 1px solid var(--muted);
  }}
  .sub-grupo.visible {{ display: grid; }}
  .sub-grupo.dos {{ grid-template-columns: repeat(2, 1fr); }}
  .sub-btn {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 5px 4px;
    font-family: inherit;
    font-size: 10px;
    cursor: pointer;
    text-align: center;
  }}
  .sub-btn.activo {{
    background: var(--border);
    color: var(--bg);
    font-weight: 700;
  }}
  .zoom-barra {{
    display: grid;
    grid-template-columns: 1fr 1fr 1.4fr;
    gap: 4px;
    padding-top: 5px;
    border-top: 1px solid var(--muted);
  }}

  /* Leyenda flotante compacta abajo a la derecha */
  #leyenda-flotante {{
    position: fixed;
    bottom: 12px;
    right: 12px;
    width: 260px;
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 9px 10px;
    z-index: 20;
    font-size: 11px;
  }}
  #leyenda-titulo {{
    font-weight: 700;
    text-transform: uppercase;
    font-size: 10px;
    border-bottom: 1px solid var(--muted);
    padding-bottom: 4px;
    margin-bottom: 6px;
  }}
  .ley-fila {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 2px 0;
    gap: 8px;
  }}
  .muestra {{
    display: inline-block;
    width: 11px;
    height: 11px;
    border: 1px solid var(--border);
    vertical-align: middle;
    margin-right: 6px;
  }}
  .gradiente {{
    height: 10px;
    border: 1px solid var(--border);
    background: linear-gradient(90deg, #000000 0%, #808080 50%, #FFFFFF 100%);
    margin: 4px 0;
  }}
  .grad-extremos {{
    display: flex;
    justify-content: space-between;
    font-size: 10px;
    color: var(--sub);
  }}

  /* Barra de estado compacta abajo a la izquierda */
  #estado-barra {{
    position: fixed;
    bottom: 12px;
    left: 12px;
    max-width: calc(100vw - 296px);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 5px 9px;
    font-size: 10px;
    z-index: 20;
  }}

  /* Modal de métricas y matriz de confusión [5] */
  #panel-metricas {{
    position: fixed;
    inset: 0;
    background: rgba(255, 255, 255, 0.92);
    z-index: 30;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }}
  #panel-metricas.visible {{ display: flex; }}
  .modal-caja {{
    width: 100%;
    max-width: 920px;
    max-height: 90vh;
    overflow: auto;
    background: var(--bg);
    border: 1px solid var(--border);
    padding: 18px;
  }}
  .modal-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  .modal-top h2 {{ font-size: 14px; text-transform: uppercase; }}
  .modal-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  .caja {{
    border: 1px solid var(--border);
    padding: 12px;
    background: var(--bg);
  }}
  .caja h3 {{
    font-size: 12px;
    text-transform: uppercase;
    border-bottom: 1px solid var(--muted);
    padding-bottom: 5px;
    margin-bottom: 10px;
  }}
  .kpi-fila {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 14px;
  }}
  .kpi {{
    border: 1px solid var(--border);
    background: var(--panel);
    padding: 8px;
  }}
  .kpi span {{ display: block; font-size: 10px; color: var(--sub); text-transform: uppercase; }}
  .kpi strong {{ font-size: 15px; }}
  .tabla-tecnica {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
  }}
  .tabla-tecnica th, .tabla-tecnica td {{
    border: 1px solid var(--border);
    padding: 5px 7px;
    text-align: left;
  }}
  .tabla-tecnica thead th {{ background: var(--panel); }}
  .tabla-tecnica td.diag {{ background: #E8E8E8; font-weight: 700; }}
  .tabla-tecnica .sub {{ display: block; font-size: 9px; font-weight: 400; color: var(--sub); }}
  .barra-item {{ margin-bottom: 8px; }}
  .barra-etiqueta {{ display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 2px; }}
  .barra-pista {{ height: 9px; background: var(--panel); border: 1px solid var(--border); }}
  .barra-relleno {{ height: 100%; background: var(--border); }}
  @media (max-width: 780px) {{
    .modal-grid, .kpi-fila {{ grid-template-columns: 1fr; }}
    #menu-flotante {{ width: 220px; }}
    #leyenda-flotante {{ width: 220px; }}
  }}
</style>
</head>
<body>

<div id="escenario" title="Rueda: zoom | Arrastrar: mover | Doble clic: ajustar">
  <div id="capa-mapa">
    <img id="mapa-img" src="data:image/png;base64,{img_falso_color}" alt="Mapa ráster">
  </div>
</div>

<aside id="menu-flotante">
  <div class="menu-cabecera">
    <span>Visor Forestal</span>
    <button id="btn-colapsar" class="btn-icono" title="Contraer/expandir menú">-</button>
  </div>
  <div id="menu-cuerpo">
    <div class="meta-mini">
      <strong>{archivo_nombre}</strong><br>
      {origen_txt} | {raster['ancho']}x{raster['alto']} px<br>
      {html.escape(raster['crs'])} | {coord_txt}
    </div>
    <button class="menu-btn activo" data-modo="normal">[0] Vista Normal</button>
    <button class="menu-btn" data-modo="base">[1] Imagen Base / Falso Color</button>
    <button class="menu-btn" data-modo="ndvi">[2] Indice Vegetacion (NDVI)</button>
    <button class="menu-btn" data-modo="kmeans">[3] No Supervisada</button>
    <button class="menu-btn" data-modo="rf">[4] Supervisada (Random Forest)</button>
    <button class="menu-btn" data-modo="metricas">[5] Metricas y Matriz</button>

    <div id="sub-base" class="sub-grupo">
      <button class="sub-btn activo" data-capa="falso_color">Falso Color</button>
      <button class="sub-btn" data-capa="rgb">RGB</button>
      <button class="sub-btn" data-capa="nir">NIR</button>
    </div>

    <div id="sub-ndvi" class="sub-grupo dos">
      <button class="sub-btn activo" data-capa="ndvi">NDVI</button>
      <button class="sub-btn" data-capa="dif_esp">Dif. Espectral</button>
    </div>

    <div class="zoom-barra">
      <button id="btn-zoom-in" class="sub-btn">Zoom +</button>
      <button id="btn-zoom-out" class="sub-btn">Zoom -</button>
      <button id="btn-zoom-fit" class="sub-btn">Ajustar</button>
    </div>

    <div id="info-modo" class="info-modo">
      <div class="info-modo-titulo">SIG</div>
      <div id="info-modo-texto"></div>
    </div>
  </div>
</aside>

<div id="leyenda-flotante">
  <div id="leyenda-titulo">[0] Vista Normal (RGB)</div>
  <div id="leyenda-cuerpo"></div>
</div>

<div id="estado-barra">Zoom: 100% | Arrastra para mover, rueda para zoom</div>

<section id="panel-metricas" aria-label="Métricas y Matriz de Confusión">
  <div class="modal-caja">
    <div class="modal-top">
      <h2>[5] Métricas de Clasificación y Matriz de Confusión</h2>
      <button id="btn-cerrar-metricas" class="sub-btn">Cerrar [ESC]</button>
    </div>
    <div class="kpi-fila">
      <div class="kpi"><span>Exactitud Global RF</span><strong>{rf['exactitud'] * 100:.2f}%</strong></div>
      <div class="kpi"><span>NDVI Medio</span><strong>{ndvi_med:.3f}</strong></div>
      <div class="kpi"><span>Train / Test RF</span><strong>{rf['n_entrenamiento']} / {rf['n_prueba']}</strong></div>
      <div class="kpi"><span>Centro Escena</span><strong>{coord_txt}</strong></div>
    </div>
    <div class="modal-grid">
      <div class="caja">
        <h3>Matriz de Confusión (Random Forest)</h3>
        {tabla_confusion}
      </div>
      <div class="caja">
        <h3>Importancia de Variables</h3>
        {barras_importancia}
      </div>
    </div>
    <div class="modal-grid">
      <div class="caja">
        <h3>Random Forest por Cobertura</h3>
        <table class="tabla-tecnica">
          <thead><tr><th>ID</th><th>Clase</th><th>Píxeles</th><th>Área %</th><th>Prec.</th><th>Rec.</th><th>F1</th></tr></thead>
          <tbody>{filas_rf}</tbody>
        </table>
      </div>
      <div class="caja">
        <h3>K-Means (k={kmeans['n_clusters']}, Inercia: {kmeans['inercia']})</h3>
        <table class="tabla-tecnica">
          <thead><tr><th>ID</th><th>Clúster</th><th>Píxeles</th><th>Área %</th><th>NDVI Med.</th></tr></thead>
          <tbody>{filas_kmeans}</tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<script>
  const CAPAS = {{
    normal: {{
      src: "data:image/png;base64,{img_rgb}",
      titulo: "[0] Vista Normal (RGB)",
      leyenda: "<div>Imagen en color natural (rojo, verde, azul), similar a como se veria a simple vista.</div>",
      info: "<strong>RGB:</strong> para reconocer formas, caminos, claros y zonas de bosque antes de analizar los mapas tecnicos."
    }},
    falso_color: {{
      src: "data:image/png;base64,{img_falso_color}",
      titulo: "[1] Falso Color (NIR-R-G)",
      leyenda: "<div>La vegetacion vigorosa resalta porque refleja mucho en el infrarrojo cercano (NIR). Suelo o claros se ven mas apagados.</div>",
      info: "<strong>NIR:</strong> combina (NIR, Rojo, Verde) resaltara, distinguir mejor bosque sano, suelo y areas intervenidas."
    }},
    rgb: {{
      src: "data:image/png;base64,{img_rgb}",
      titulo: "[1] Color Natural (RGB)",
      leyenda: "<div>Composicion Red-Green-Blue con realce de contraste (2%-98%).</div>",
      info: "<strong>Imagen base (RGB):</strong> composicion en color natural usando las bandas visibles. Es util para ubicar visualmente la zona, pero no separa tan bien la salud de la vegetacion como el falso color o el NDVI."
    }},
    nir: {{
      src: "data:image/png;base64,{img_nir_grises}",
      titulo: "[1] Banda NIR (Grises)",
      leyenda: "<div class='gradiente'></div><div class='grad-extremos'><span>Bajo NIR</span><span>Alto NIR</span></div>",
      info: "<strong>Banda NIR:</strong> muestra solo el infrarrojo cercano. La vegetacion sana refleja mucho NIR (tono claro); suelo o vegetacion estresada refleja menos (tono oscuro)."
    }},
    ndvi: {{
      src: "data:image/png;base64,{img_ndvi}",
      titulo: "[2] Indice NDVI",
      leyenda: "<div class='gradiente'></div><div class='grad-extremos'><span>Min: {ndvi_min}</span><span>Med: {ndvi_med}</span><span>Max: {ndvi_max}</span></div>",
      info: "<strong>Indice de vegetacion (NDVI):</strong> mide el vigor de la vegetacion usando (NIR - Rojo) / (NIR + Rojo). Valores altos (claros) = vegetacion mas sana/densa; valores bajos (oscuros) = suelo, poca vegetacion o dano forestal."
    }},
    dif_esp: {{
      src: "data:image/png;base64,{img_dif_esp}",
      titulo: "[2] Dif. Espectral (NIR - Red)",
      leyenda: "<div class='gradiente'></div><div class='grad-extremos'><span>Suelo / Dano</span><span>Bosque Sano</span></div>",
      info: "<strong>Diferencia espectral (NIR-Red):</strong> resalta la separacion entre vegetacion y no-vegetacion. Es una medida simple que apoya al NDVI para detectar zonas con posible perdida de cobertura."
    }},
    kmeans: {{
      src: "data:image/png;base64,{img_kmeans}",
      titulo: "[3] K-Means (k={kmeans['n_clusters']})",
      leyenda: `{leyenda_kmeans_items}`,
      info: "<strong>No supervisada:</strong> el algoritmo agrupa pixeles por similitud espectral SIN usar ejemplos previos. Aqui los grupos se ordenan por NDVI medio para interpretar: bosque sano, bosque danado/deforestacion y suelo/otros. Es exploratoria: muestra patrones, no 'verdad de campo'."
    }},
    rf: {{
      src: "data:image/png;base64,{img_rf}",
      titulo: "[4] Random Forest ({rf['exactitud'] * 100:.1f}%)",
      leyenda: `{leyenda_rf_items}`,
      info: "<strong>Supervisada (Random Forest):</strong> el modelo aprende con muestras etiquetadas (ejemplos de cada clase) y luego clasifica toda la imagen. Permite evaluar calidad con exactitud y matriz de confusion."
    }}
  }};;

  const escenario = document.getElementById('escenario');
  const capaMapa = document.getElementById('capa-mapa');
  const mapaImg = document.getElementById('mapa-img');
  const estadoBarra = document.getElementById('estado-barra');
  const leyendaTitulo = document.getElementById('leyenda-titulo');
  const leyendaCuerpo = document.getElementById('leyenda-cuerpo');
  const panelMetricas = document.getElementById('panel-metricas');
  const subBase = document.getElementById('sub-base');
  const subNdvi = document.getElementById('sub-ndvi');
  const infoModoTexto = document.getElementById('info-modo-texto');

  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let arrastrando = false;
  let inicioX = 0;
  let inicioY = 0;
  let modoActual = 'normal';
  let subBaseActual = 'falso_color';
  let subNdviActual = 'ndvi';

  function aplicarTransform() {{
    capaMapa.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{zoom}})`;
    estadoBarra.textContent = `Zoom: ${{Math.round(zoom * 100)}}% | Rueda: zoom | Arrastrar: mover | Doble clic: ajustar`;
  }}

  function ajustarAPantalla() {{
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const iw = mapaImg.naturalWidth || {raster['ancho']};
    const ih = mapaImg.naturalHeight || {raster['alto']};
    zoom = Math.min(vw / iw, vh / ih);
    panX = (vw - iw * zoom) / 2;
    panY = (vh - ih * zoom) / 2;
    aplicarTransform();
  }}

  function zoomHacia(factor, cx, cy) {{
    const nuevoZoom = Math.min(16, Math.max(0.2, zoom * factor));
    const ratio = nuevoZoom / zoom;
    panX = cx - (cx - panX) * ratio;
    panY = cy - (cy - panY) * ratio;
    zoom = nuevoZoom;
    aplicarTransform();
  }}

  function mostrarCapa(clave) {{
    const info = CAPAS[clave];
    if (!info) return;
    mapaImg.src = info.src;
    leyendaTitulo.textContent = info.titulo;
    leyendaCuerpo.innerHTML = info.leyenda;
    infoModoTexto.innerHTML = info.info || '';
  }}

  function actualizarModo(modo) {{
    modoActual = modo;
    document.querySelectorAll('.menu-btn').forEach((b) => {{
      b.classList.toggle('activo', b.dataset.modo === modo);
    }});
    subBase.classList.toggle('visible', modo === 'base');
    subNdvi.classList.toggle('visible', modo === 'ndvi');

    if (modo === 'metricas') {{
      panelMetricas.classList.add('visible');
      return;
    }}
    panelMetricas.classList.remove('visible');
    if (modo === 'normal') mostrarCapa('normal');
    else if (modo === 'base') mostrarCapa(subBaseActual);
    else if (modo === 'ndvi') mostrarCapa(subNdviActual);
    else if (modo === 'kmeans') mostrarCapa('kmeans');
    else if (modo === 'rf') mostrarCapa('rf');
  }}

  document.querySelectorAll('.menu-btn').forEach((btn) => {{
    btn.addEventListener('click', () => actualizarModo(btn.dataset.modo));
  }});

  document.querySelectorAll('.sub-grupo .sub-btn').forEach((btn) => {{
    btn.addEventListener('click', () => {{
      btn.parentElement.querySelectorAll('.sub-btn').forEach((b) => b.classList.remove('activo'));
      btn.classList.add('activo');
      const capa = btn.dataset.capa;
      if (btn.parentElement.id === 'sub-base') subBaseActual = capa;
      if (btn.parentElement.id === 'sub-ndvi') subNdviActual = capa;
      mostrarCapa(capa);
    }});
  }});

  document.getElementById('btn-colapsar').addEventListener('click', (e) => {{
    const menu = document.getElementById('menu-flotante');
    menu.classList.toggle('colapsado');
    e.target.textContent = menu.classList.contains('colapsado') ? '+' : '-';
  }});

  document.getElementById('btn-cerrar-metricas').addEventListener('click', () => {{
    actualizarModo('rf');
  }});
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'Escape' && panelMetricas.classList.contains('visible')) {{
      actualizarModo('rf');
    }}
  }});

  document.getElementById('btn-zoom-in').addEventListener('click', () => zoomHacia(1.3, window.innerWidth / 2, window.innerHeight / 2));
  document.getElementById('btn-zoom-out').addEventListener('click', () => zoomHacia(0.77, window.innerWidth / 2, window.innerHeight / 2));
  document.getElementById('btn-zoom-fit').addEventListener('click', ajustarAPantalla);

  escenario.addEventListener('wheel', (e) => {{
    e.preventDefault();
    zoomHacia(e.deltaY < 0 ? 1.15 : 0.87, e.clientX, e.clientY);
  }}, {{ passive: false }});

  escenario.addEventListener('mousedown', (e) => {{
    arrastrando = true;
    inicioX = e.clientX - panX;
    inicioY = e.clientY - panY;
    escenario.classList.add('arrastrando');
  }});
  window.addEventListener('mousemove', (e) => {{
    if (!arrastrando) return;
    panX = e.clientX - inicioX;
    panY = e.clientY - inicioY;
    aplicarTransform();
  }});
  window.addEventListener('mouseup', () => {{
    arrastrando = false;
    escenario.classList.remove('arrastrando');
  }});
  escenario.addEventListener('dblclick', ajustarAPantalla);
  window.addEventListener('resize', ajustarAPantalla);

  mapaImg.addEventListener('load', () => {{
    if (!mapaImg.dataset.inicializado) {{
      mapaImg.dataset.inicializado = '1';
      ajustarAPantalla();
      actualizarModo('normal');
    }}
  }}, {{ once: false }});

  if (mapaImg.complete) {{
    ajustarAPantalla();
    actualizarModo('normal');
  }} else {{
    actualizarModo('normal');
  }}
</script>
</body>
</html>
"""

    ruta_html = Path(ruta_salida).resolve()
    ruta_html.parent.mkdir(parents=True, exist_ok=True)
    ruta_html.write_text(html_contenido, encoding="utf-8")

    if abrir_navegador:
        webbrowser.open(ruta_html.as_uri())

    return ruta_html


def ejecutar_flujo(
    ruta_tif: str | Path | None = None,
    n_clusters: int = 3,
    ruta_html: str | Path = "visor_forestal.html",
    abrir_navegador: bool = True,
    orden_bandas: str = "auto",
) -> dict[str, Any]:
    """Orquesta el flujo completo de procesamiento ráster, clasificación y visor."""
    raster = cargar_o_generar_raster(ruta_tif, orden_bandas=orden_bandas)
    indices = calcular_indices(raster)
    kmeans = clasificacion_no_supervisada(indices, n_clusters=n_clusters)

    if raster["etiquetas_referencia"] is not None:
        muestras = muestrear_etiquetas(raster["etiquetas_referencia"])
    else:
        muestras = generar_muestras_desde_ndvi(indices)

    rf = clasificacion_supervisada(indices, muestras)

    resultados = {
        "raster": raster,
        "indices": indices,
        "kmeans": kmeans,
        "random_forest": rf,
    }
    ruta_generada = generar_visor_html(
        resultados,
        ruta_salida=ruta_html,
        abrir_navegador=abrir_navegador,
    )
    resultados["ruta_html"] = str(ruta_generada)
    return resultados


def _parsear_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clasificación ráster forestal (NDVI, K-Means y Random Forest) con visor HTML."
    )
    parser.add_argument(
        "--tif",
        type=str,
        default=None,
        help="Ruta al GeoTIFF, .zip o .SAFE de Sentinel-2. Si se omite, lee el más reciente en datos/.",
    )
    parser.add_argument(
        "--orden",
        type=str,
        default="auto",
        choices=["auto", "rgb_nir", "bgr_nir"],
        help="Orden de bandas si el GeoTIFF de 4 bandas no trae metadatos (bgr_nir para B02,B03,B04,B08).",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=3,
        help="Número de clústeres para K-Means (por defecto: 3).",
    )
    parser.add_argument(
        "--salida",
        type=str,
        default="visor_forestal.html",
        help="Ruta del archivo HTML generado (por defecto: visor_forestal.html).",
    )
    parser.add_argument(
        "--sin-navegador",
        action="store_true",
        help="Genera el visor HTML sin abrir automáticamente el navegador.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parsear_argumentos()
    res = ejecutar_flujo(
        ruta_tif=args.tif,
        n_clusters=args.clusters,
        ruta_html=args.salida,
        abrir_navegador=not args.sin_navegador,
        orden_bandas=args.orden,
    )
    print(f"Ráster procesado : {res['raster']['ruta']}")
    print(f"Centro (Lat,Lon) : {res['raster']['centro_geo']}")
    print(f"Exactitud RF     : {res['random_forest']['exactitud'] * 100:.2f}%")
    print(f"Visor HTML       : {res['ruta_html']}")
