"""Crea catalogo.json: 12 inmuebles ficticios para el sitio publico (2 por distrito).

Uso:  python crear_catalogo.py   (lee cotizaciones.csv y lo limpia con modelos_comunes)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "modelos"))
from modelos_comunes import DISTRITOS, limpiar_cotizaciones  # noqa: E402

COLUMNAS = ["distrito", "m2", "habitaciones", "banos", "antiguedad_inmueble", "piso", "cochera"]


def main():
    df = limpiar_cotizaciones(pd.read_csv(AQUI / "cotizaciones.csv")).dropna(subset=COLUMNAS)
    rng = np.random.default_rng(7)
    elegidos = []
    for distrito in DISTRITOS:
        del_distrito = df[df["distrito"] == distrito]
        for idx in rng.choice(del_distrito.index, size=2, replace=False):
            fila = del_distrito.loc[idx, COLUMNAS]
            elegidos.append({
                "titulo": (f"Departamento de {int(fila['habitaciones'])} "
                           f"{'habitación' if int(fila['habitaciones']) == 1 else 'habitaciones'} en {distrito}"),
                "distrito": distrito,
                "m2": round(float(fila["m2"]), 1),
                "habitaciones": int(fila["habitaciones"]),
                "banos": int(fila["banos"]),
                "antiguedad_inmueble": int(fila["antiguedad_inmueble"]),
                "piso": int(fila["piso"]),
                "cochera": str(fila["cochera"]),
            })
    for i, inmueble in enumerate(elegidos, start=1):
        inmueble["id"] = i
    with open(AQUI / "catalogo.json", "w", encoding="utf-8") as f:
        json.dump(elegidos, f, ensure_ascii=False, indent=2)
    print(f"catalogo.json: {len(elegidos)} inmuebles")


if __name__ == "__main__":
    main()
