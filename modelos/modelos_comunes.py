"""Preparacion de datos compartida por el entrenamiento y por la API.

Asi el entrenamiento y la aplicacion limpian y calculan las columnas exactamente igual.
"""
import numpy as np
import pandas as pd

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


CARGA_MEDIA = 0.25      # cuota de hasta 25 % del ingreso: riesgo bajo (si no hay atrasos)
CARGA_ALTA = 0.35       # cuota mayor a 35 % del ingreso: limite recomendado del cotizador
ATRASOS_ALTOS = 2       # dos o mas atrasos en los ultimos 2 anios


def asignar_segmento_riesgo(df):
    """Segmento de riesgo por regla de negocio (no por algoritmo).

    C (riesgo alto):  carga mayor a 35 % o dos o mas atrasos.
    B (riesgo medio): carga de 25 % a 35 %, o un atraso.
    A (riesgo bajo):  carga hasta 25 % y sin atrasos.
    Exige la carga calculada: quien llama debe completar el ingreso antes (ver entrenar).
    """
    carga, atrasos = df["carga"], df["atrasos_2_anios"]
    if carga.isna().any():
        raise ValueError("Hay clientes sin carga: completa el ingreso antes de segmentar.")
    alto = (carga > CARGA_ALTA) | (atrasos >= ATRASOS_ALTOS)
    medio = (carga > CARGA_MEDIA) | (atrasos == 1)
    segmento = np.select([alto, medio], ["C", "B"], default="A")
    return pd.Series(segmento, index=df.index)


def agregar_tendencia_distrito(df):
    """Una columna por distrito: el mes solo cuenta para ese distrito.

    Asi cada zona tiene su propia pendiente (Miraflores sube mas rapido que Callao).
    """
    df = df.copy()
    for distrito in DISTRITOS:
        df[f"t_{distrito}"] = np.where(df["distrito"] == distrito, df["mes_index"], 0.0)
    return df
