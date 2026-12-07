"""Preparacion de datos compartida por el entrenamiento y por la API.

Asi el entrenamiento y la aplicacion limpian y calculan las columnas exactamente igual.
"""
import numpy as np

DISTRITOS = ["Miraflores", "San Isidro", "Barranco", "Surco",
             "La Molina", "Jesus Maria", "San Miguel", "Callao"]
_MAPA_DISTRITO = {d.lower(): d for d in DISTRITOS}
M2_MAXIMO = 260          # por encima de esto se considera error de captura


def limpiar_cotizaciones(df):
    """Corrige los errores de captura: nombres de distrito, m2 atipicos y mayusculas."""
    df = df.copy()
    df["distrito"] = df["distrito"].astype(str).str.strip().str.lower().map(_MAPA_DISTRITO)
    df.loc[df["m2"] > M2_MAXIMO, "m2"] = np.nan
    df["cochera"] = df["cochera"].astype(str).str.strip().str.capitalize()
    return df


def agregar_derivadas(df):
    """Calcula las columnas de riesgo: carga de la cuota y ratio de deuda."""
    df = df.copy()
    df["carga"] = df["cuota_mensual"] / df["ingreso_mensual"]
    df["ratio_deuda"] = df["deudas_mensuales"] / df["ingreso_mensual"]
    return df


def agregar_estacionalidad(df):
    """Convierte el mes en seno y coseno para captar la estacionalidad del mercado."""
    df = df.copy()
    mes = df["mes_index"] % 12
    df["sen_mes"] = np.sin(2 * np.pi * mes / 12)
    df["cos_mes"] = np.cos(2 * np.pi * mes / 12)
    return df


def agregar_tendencia_distrito(df):
    """Una columna por distrito: el mes solo cuenta para ese distrito.

    Asi cada zona tiene su propia pendiente (Miraflores sube mas rapido que Callao).
    """
    df = df.copy()
    for distrito in DISTRITOS:
        df[f"t_{distrito}"] = np.where(df["distrito"] == distrito, df["mes_index"], 0.0)
    return df
