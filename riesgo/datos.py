"""Descarga, validación y limpieza de los datos públicos de UCI."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
CARPETA = Path(__file__).resolve().parents[1] / "datos"
ARCHIVO = CARPETA / "clientes.csv"

# De septiembre (1, el mes más reciente) a abril de 2005 (6).
ESTADOS = [f"estado_{i}" for i in range(1, 7)]
SALDOS = [f"saldo_{i}" for i in range(1, 7)]
PAGOS = [f"pago_{i}" for i in range(1, 7)]
SENSIBLES = ["sexo", "educacion", "estado_civil", "edad"]
OBJETIVO = "impago"
COLUMNAS = ["id", "limite", *SENSIBLES, *ESTADOS, *SALDOS, *PAGOS, OBJETIVO]


def descargar() -> pd.DataFrame:
    with urllib.request.urlopen(URL, timeout=120) as r:
        comprimido = zipfile.ZipFile(io.BytesIO(r.read()))
    excel = next(n for n in comprimido.namelist() if n.endswith(".xls"))
    datos = pd.read_excel(io.BytesIO(comprimido.read(excel)), header=1, engine="calamine")
    if datos.shape[1] != len(COLUMNAS):
        raise ValueError(f"Se esperaban {len(COLUMNAS)} columnas y llegaron {datos.shape[1]}")
    datos.columns = COLUMNAS
    return datos


def validar(datos: pd.DataFrame) -> None:
    """Falla pronto si el archivo no es el que se espera."""
    problemas = []
    if datos.isna().any().any():
        problemas.append("hay valores vacíos")
    if not datos["id"].is_unique:
        problemas.append("hay clientes repetidos por id")
    if not set(datos[OBJETIVO].unique()) <= {0, 1}:
        problemas.append("el objetivo no es 0 o 1")
    if (datos["limite"] <= 0).any():
        problemas.append("hay límites de crédito en cero o negativos")
    if not datos[ESTADOS].isin(range(-2, 10)).all().all():
        problemas.append("hay estados de pago fuera de -2 a 9")
    if (datos[PAGOS] < 0).any().any():
        problemas.append("hay pagos negativos")
    if problemas:
        raise ValueError("Datos no válidos: " + "; ".join(problemas))


def limpiar(datos: pd.DataFrame) -> pd.DataFrame:
    """Quita filas idénticas y agrupa los códigos que la fuente no documenta."""
    limpio = datos.drop_duplicates(subset=[c for c in COLUMNAS if c != "id"]).copy()
    # La fuente documenta educación 1 a 4 y estado civil 1 a 3; aparecen también 0, 5 y 6.
    limpio["educacion"] = limpio["educacion"].where(limpio["educacion"].isin([1, 2, 3]), 4)
    limpio["estado_civil"] = limpio["estado_civil"].where(limpio["estado_civil"].isin([1, 2]), 3)
    return limpio.reset_index(drop=True)


def cargar() -> pd.DataFrame:
    if not ARCHIVO.exists():
        CARPETA.mkdir(exist_ok=True)
        descargar().to_csv(ARCHIVO, index=False)
    datos = pd.read_csv(ARCHIVO)
    validar(datos)
    return limpiar(datos)


if __name__ == "__main__":
    d = cargar()
    print(f"{len(d):,} clientes, {d[OBJETIVO].mean():.1%} con impago")
