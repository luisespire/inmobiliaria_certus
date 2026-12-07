"""Crea catalogo.json (un inmueble ficticio por distrito) e ilustraciones referenciales en web/img/.

Uso:  python crear_catalogo.py   (lee cotizaciones.csv y lo limpia con modelos_comunes)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "modelos"))
from modelos_comunes import DISTRITOS, limpiar_cotizaciones  # noqa: E402

COLUMNAS = ["distrito", "m2", "habitaciones", "banos", "antiguedad_inmueble", "piso", "cochera"]
PALETA = {
    "Miraflores": ("#14213d", "#3b4f7a"), "San Isidro": ("#2d3e5f", "#8a6d3b"),
    "Barranco": ("#1f3b4d", "#5b8a86"), "Surco": ("#3a2e4f", "#7f6a92"),
    "La Molina": ("#2b3a2f", "#6f8c6a"), "Jesus Maria": ("#4a3a2a", "#b8862a"),
    "San Miguel": ("#1d2b44", "#44598a"), "Callao": ("#33404f", "#9aa8b8"),
}


def nombre_archivo(distrito):
    return distrito.lower().replace(" ", "-").replace("í", "i") + ".svg"


def ilustracion(inm, pisos):
    """Fachada sencilla en SVG. Es referencial: no muestra el inmueble real."""
    arriba, abajo = PALETA[inm["distrito"]]
    ventanas = []
    for piso in range(pisos):
        for col in range(3):
            x = 300 + col * 80
            y = 430 - (piso + 1) * 58
            ventanas.append(f'<rect x="{x}" y="{y}" width="48" height="36" rx="3" fill="#f6f1e7" opacity="0.85"/>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500" role="img" aria-label="Imagen referencial de {inm["titulo"]}">
  <defs><linearGradient id="cielo" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{arriba}"/><stop offset="1" stop-color="{abajo}"/></linearGradient></defs>
  <rect width="800" height="500" fill="url(#cielo)"/>
  <circle cx="650" cy="110" r="42" fill="#f6f1e7" opacity="0.18"/>
  <rect x="240" y="{430 - pisos * 58 - 24}" width="320" height="{pisos * 58 + 24}" fill="#f6f1e7" opacity="0.10"/>
  <rect x="280" y="{430 - pisos * 58 - 20}" width="240" height="{pisos * 58 + 20}" fill="#0f172a" opacity="0.35"/>
  {''.join(ventanas)}
  <rect x="0" y="430" width="800" height="70" fill="#0f172a" opacity="0.45"/>
  <text x="400" y="478" text-anchor="middle" font-family="Georgia, serif" font-size="22" fill="#f6f1e7">{inm["distrito"]} · imagen referencial</text>
</svg>
'''


def main():
    df = limpiar_cotizaciones(pd.read_csv(AQUI / "cotizaciones.csv")).dropna(subset=COLUMNAS)
    rng = np.random.default_rng(7)
    elegidos = []
    (RAIZ / "web" / "img").mkdir(parents=True, exist_ok=True)
    for distrito in DISTRITOS:
        del_distrito = df[df["distrito"] == distrito]
        idx = rng.choice(del_distrito.index)
        fila = del_distrito.loc[idx, COLUMNAS]
        habitaciones = int(fila["habitaciones"])
        inm = {
            "titulo": (f"Departamento de {habitaciones} "
                       f"{'habitación' if habitaciones == 1 else 'habitaciones'} en {distrito}"),
            "distrito": distrito,
            "m2": round(float(fila["m2"]), 1),
            "habitaciones": habitaciones,
            "banos": int(fila["banos"]),
            "antiguedad_inmueble": int(fila["antiguedad_inmueble"]),
            "piso": int(fila["piso"]),
            "cochera": str(fila["cochera"]),
            "imagen": f"img/{nombre_archivo(distrito)}",
        }
        (RAIZ / "web" / inm["imagen"]).write_text(ilustracion(inm, pisos=min(max(inm["piso"], 3), 9)), encoding="utf-8")
        elegidos.append(inm)
    for i, inmueble in enumerate(elegidos, start=1):
        inmueble["id"] = i
    with open(AQUI / "catalogo.json", "w", encoding="utf-8") as f:
        json.dump(elegidos, f, ensure_ascii=False, indent=2)
    print(f"catalogo.json: {len(elegidos)} inmuebles; ilustraciones en web/img/")


if __name__ == "__main__":
    main()
