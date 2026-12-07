"""Genera los datos ficticios de la inmobiliaria (negocio de prueba, no real).

Tablas:
  mercado_mensual.csv   precio por m2 de cada distrito y mes (36 meses).
                        Target de Ridge (proyeccion de la tendencia).
  cotizaciones.csv      una fila por cotizacion con credito.
                        Targets: precio_cierre (Boosting) e incumplio (Regresion logistica).
                        (El arbol de decision usa el mismo target.)

La regla de cada variable se define aqui primero; el ruido va despues.
Semilla fija: el resultado es reproducible.

Uso:  python generar_datos.py   (crea los CSV en esta misma carpeta)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 2026
N_COTIZACIONES = 20_000
MESES = 36                      # enero 2024 a diciembre 2026
TASA_ANUAL = 0.10               # supuesto del negocio ficticio
COMISION = 0.02                 # supuesto: comision del asesor sobre precio de cierre (no se usa en el modelo)
AHORRO_INICIAL = 0.20           # cuota inicial: el credito es 80 % del precio
CARPETA = Path(__file__).resolve().parent

# Distrito -> (precio base por m2 en S/ en enero 2024, tendencia anual de precio, prima por zona)
DISTRITOS = {
    "Miraflores":    (4800, 0.040, 1.10),
    "San Isidro":    (5200, 0.035, 1.15),
    "Barranco":      (4500, 0.030, 1.05),
    "Surco":         (3900, 0.025, 1.00),
    "La Molina":     (4100, 0.020, 1.02),
    "Jesus Maria":   (3800, 0.010, 0.98),
    "San Miguel":    (3300, 0.000, 0.95),
    "Callao":        (2400, -0.020, 0.85),
}
PLAZOS = [10, 15, 20, 25, 30]


def generar_mercado(rng: np.random.Generator) -> pd.DataFrame:
    filas = []
    for distrito, (base, tendencia, _) in DISTRITOS.items():
        for mes in range(MESES):
            anios = mes / 12
            estacional = 1 + 0.02 * np.sin(2 * np.pi * mes / 12)   # subidas y bajas del ano
            ruido = rng.normal(0, 0.01)                              # ruido mensual del mercado
            precio_m2 = base * (1 + tendencia) ** anios * estacional * (1 + ruido)
            filas.append({
                "distrito": distrito,
                "mes_index": mes,
                "anio": 2024 + mes // 12,
                "mes": mes % 12 + 1,
                "precio_m2": round(precio_m2, 2),
            })
    return pd.DataFrame(filas)


def generar_cotizaciones(rng: np.random.Generator, mercado: pd.DataFrame) -> pd.DataFrame:
    n = N_COTIZACIONES
    nombres = list(DISTRITOS.keys())
    distrito = rng.choice(nombres, n)
    mes_index = rng.integers(0, MESES, n)

    m2 = rng.uniform(40, 250, n)
    habitaciones = np.clip(np.round(m2 / 35 + rng.normal(0, 0.8, n)), 1, 5).astype(int)
    banos = np.clip(np.round(habitaciones / 2 + rng.normal(0, 0.5, n)), 1, 4).astype(int)
    antiguedad = rng.integers(0, 41, n)
    piso = rng.integers(1, 21, n)
    cochera = np.where(rng.uniform(size=n) < 0.55, "Si", "No")

    # Precio por m2 del distrito en ese mes (salio de la tabla de mercado, no entra como entrada)
    indice = mercado.set_index(["distrito", "mes_index"])["precio_m2"]
    precio_m2_mes = np.array([indice[(d, m)] for d, m in zip(distrito, mes_index)])
    prima = np.array([DISTRITOS[d][2] for d in distrito])

    # Regla del precio de cierre: superficie x precio m2 x prima de zona, con depreciacion y bonos
    precio_cierre = (
        m2 * precio_m2_mes * prima
        * (1 - 0.004 * antiguedad)                       # cada ano pierde 0,4 %
        * (1 + 0.03 * (piso >= 10))                      # pisos altos valen mas
        * (1 + 0.04 * (cochera == "Si"))                 # cochera suma
        * (1 + rng.normal(0, 0.03, n))                   # ruido de negociacion
    )
    precio_cierre = np.round(precio_cierre, -2)

    # Cliente: antiguedad y atrasos (el ingreso se deriva de la cuota, mas abajo)
    antig_laboral = rng.integers(0, 26, n)
    atrasos = rng.poisson(np.clip(0.8 - 0.03 * antig_laboral, 0.05, None))

    # Credito: 80 % del precio, plazo elegido, tasa fija
    plazo = rng.choice(PLAZOS, n)
    monto = precio_cierre * (1 - AHORRO_INICIAL)
    r = TASA_ANUAL / 12
    n_cuotas = plazo * 12
    cuota = monto * r / (1 - (1 + r) ** (-n_cuotas))
    cuota = np.round(cuota, 2)

    # Ingreso derivado de la cuota: cada cliente tiene una carga objetivo (cuota / ingreso).
    # Asi el ingreso es coherente con el precio de la casa que compra.
    carga_obj = np.clip(rng.lognormal(mean=np.log(0.32), sigma=0.35, size=n), 0.08, 1.3)
    ingreso = np.clip(cuota / carga_obj, 1500, None)
    deudas = np.round(ingreso * rng.uniform(0, 0.5, n) * rng.uniform(0, 1, n), -1)

    # Regla de incumplimiento: probabilidad logistica de los factores de riesgo + azar
    carga = cuota / ingreso                             # que parte del ingreso se va en la cuota
    deuda_ratio = deudas / ingreso
    z = (-1.5
         + 6.0 * (carga - 0.35)
         + 2.0 * deuda_ratio
         + 0.45 * atrasos
         - 0.06 * antig_laboral
         + rng.normal(0, 0.6, n))
    prob_incumplir = 1 / (1 + np.exp(-z))
    incumplio = (rng.uniform(size=n) < prob_incumplir).astype(int)

    df = pd.DataFrame({
        "id_cotizacion": np.arange(1, n + 1),
        "distrito": distrito,
        "mes_index": mes_index,
        "m2": np.round(m2, 1),
        "habitaciones": habitaciones,
        "banos": banos,
        "antiguedad_inmueble": antiguedad,
        "piso": piso,
        "cochera": cochera,
        "ingreso_mensual": np.round(ingreso, 2),
        "deudas_mensuales": deudas,
        "antiguedad_laboral": antig_laboral,
        "atrasos_2_anios": atrasos,
        "plazo_anios": plazo,
        "cuota_mensual": cuota,
        "precio_cierre": precio_cierre,
        "incumplio": incumplio,
    })
    return df


def ensuciar(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Errores tipicos de captura, para practicar la limpieza (Sesion 3)."""
    df = df.copy()
    for col in ["ingreso_mensual", "antiguedad_laboral"]:
        idx = rng.choice(len(df), size=int(0.02 * len(df)), replace=False)
        df.loc[idx, col] = np.nan
    idx = rng.choice(len(df), size=int(0.03 * len(df)), replace=False)
    df.loc[idx, "distrito"] = df.loc[idx, "distrito"].str.lower()
    idx = rng.choice(len(df), size=int(0.005 * len(df)), replace=False)
    df.loc[idx, "m2"] = df.loc[idx, "m2"] * 10          # valores atipicos: 400 a 2.500 m2
    return df


def main() -> None:
    rng = np.random.default_rng(SEMILLA)
    mercado = generar_mercado(rng)
    cotizaciones = generar_cotizaciones(rng, mercado)
    sucias = ensuciar(cotizaciones, rng)

    mercado.to_csv(CARPETA / "mercado_mensual.csv", index=False)
    sucias.to_csv(CARPETA / "cotizaciones.csv", index=False)
    cotizaciones.to_csv(CARPETA / "cotizaciones_limpias_referencia.csv", index=False)
    print(f"mercado_mensual.csv: {len(mercado)} filas")
    print(f"cotizaciones.csv: {len(sucias)} filas (con errores de captura)")
    print(f"tasa de incumplimiento: {cotizaciones['incumplio'].mean():.3f}")


if __name__ == "__main__":
    main()
