"""Carga los cuatro modelos y la logica del cotizador. La API solo llama a estas funciones."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent.parent                       # carpeta inmobiliaria-cotizador/
CARPETA_MODELOS = RAIZ / "modelos" / "salida"
sys.path.insert(0, str(RAIZ / "modelos"))
from modelos_comunes import agregar_derivadas, agregar_tendencia_distrito, asignar_segmento_riesgo  # noqa: E402

# Supuestos del negocio ficticio
TASA_ANUAL = 0.10
PORCENTAJE_CREDITO = 0.80        # el credito cubre el 80 % del precio
COMISION = 0.02                  # comision del asesor sobre el precio de compra
UMBRAL_REVISION = 0.25           # desde aqui el cotizador pide revision
UMBRAL_RECHAZO = 0.50            # desde aqui recomienda rechazar
MES_ACTUAL = 35                  # ultimo mes de datos: diciembre 2026

IDS = ["ridge_precio_m2", "boosting_precio", "logistica_incumplio", "arbol_decision_incumplio"]
MODELOS = {}
METADATA = {}
SEGMENTOS = {}   # segmento de riesgo por regla de negocio (A, B, C) y sus cifras reales


def cargar():
    for id_modelo in IDS:
        MODELOS[id_modelo] = joblib.load(CARPETA_MODELOS / "modelos" / f"{id_modelo}.joblib")
        ruta = CARPETA_MODELOS / "metadata" / f"{id_modelo}.json"
        METADATA[id_modelo] = json.loads(ruta.read_text(encoding="utf-8"))
    ruta = CARPETA_MODELOS / "metadata" / "segmentos_riesgo.json"
    SEGMENTOS.update(json.loads(ruta.read_text(encoding="utf-8")))
    METADATA["segmentos_riesgo"] = SEGMENTOS      # solo para /api/modelos/segmentos_riesgo


def modelos_resumen():
    return [METADATA[i] for i in IDS]


def modelo_detalle(id_modelo):
    return METADATA.get(id_modelo)


def precio_m2(distrito, mes_index):
    """Ridge: precio por m2 del distrito en un mes (puede ser futuro)."""
    mes = mes_index % 12
    X = pd.DataFrame([{
        "mes_index": mes_index,
        "sen_mes": np.sin(2 * np.pi * mes / 12),
        "cos_mes": np.cos(2 * np.pi * mes / 12),
        "distrito": distrito,
    }])
    X = agregar_tendencia_distrito(X)          # misma transformacion que en el entrenamiento
    return float(MODELOS["ridge_precio_m2"].predict(X)[0])


def precio_estimado(inmueble):
    """Boosting: precio de cierre estimado del inmueble al mes actual."""
    X = pd.DataFrame([{
        "m2": inmueble["m2"], "habitaciones": inmueble["habitaciones"],
        "banos": inmueble["banos"], "antiguedad_inmueble": inmueble["antiguedad_inmueble"],
        "piso": inmueble["piso"], "mes_index": MES_ACTUAL,
        "distrito": inmueble["distrito"], "cochera": inmueble["cochera"],
    }])
    return float(MODELOS["boosting_precio"].predict(X)[0])


def cuota_mensual(monto, plazo_anios):
    r = TASA_ANUAL / 12
    n = plazo_anios * 12
    return monto * r / (1 - (1 + r) ** (-n))


def factores_de_riesgo(carga, atrasos, antiguedad_laboral, ratio_deuda):
    texto = []
    if carga > 0.35:
        texto.append(f"La cuota compromete el {carga:.0%} del ingreso (el limite recomendado es 35 %).")
    if atrasos > 0:
        texto.append(f"Tiene {atrasos} atraso(s) en los ultimos 2 anios.")
    if antiguedad_laboral < 1:
        texto.append("Tiene menos de un anio de antiguedad laboral.")
    if ratio_deuda > 0.2:
        texto.append("Sus deudas actuales son altas frente a su ingreso.")
    return texto or ["No hay factores de riesgo destacados."]


def recomendacion(prob):
    if prob < UMBRAL_REVISION:
        return "Aprobar"
    if prob < UMBRAL_RECHAZO:
        return "Revisar"
    return "Rechazar"


def cotizar(datos):
    """Cotizacion completa: precio, credito, riesgo, proyeccion, comision y segmento."""
    inmueble = {k: datos[k] for k in ["distrito", "m2", "habitaciones", "banos",
                                      "antiguedad_inmueble", "piso", "cochera"]}
    estimado = precio_estimado(inmueble)
    precio = float(datos.get("precio_compra") or estimado)

    monto = precio * PORCENTAJE_CREDITO
    cuota = cuota_mensual(monto, datos["plazo_anios"])

    cliente = agregar_derivadas(pd.DataFrame([{
        "ingreso_mensual": datos["ingreso_mensual"],
        "deudas_mensuales": datos["deudas_mensuales"],
        "antiguedad_laboral": datos["antiguedad_laboral"],
        "atrasos_2_anios": datos["atrasos_2_anios"],
        "plazo_anios": datos["plazo_anios"],
        "cuota_mensual": cuota,
    }]))
    columnas_riesgo = ["ingreso_mensual", "deudas_mensuales", "antiguedad_laboral",
                       "atrasos_2_anios", "plazo_anios", "cuota_mensual", "carga", "ratio_deuda"]
    prob = float(MODELOS["logistica_incumplio"].predict_proba(cliente[columnas_riesgo])[0, 1])

    # Proyeccion: el precio sigue la tendencia del distrito (Ridge)
    d = datos["distrito"]
    base = precio_m2(d, MES_ACTUAL)
    v3 = precio * precio_m2(d, MES_ACTUAL + 3) / base
    v6 = precio * precio_m2(d, MES_ACTUAL + 6) / base

    # Segmento del cliente: regla de negocio (A, B o C), no un algoritmo
    segmento = str(asignar_segmento_riesgo(cliente).iloc[0])
    perfil = next(p for p in SEGMENTOS["segmentos"] if p["segmento"] == segmento)

    carga = float(cliente["carga"].iloc[0])
    return {
        "precio_estimado": round(estimado, 0),
        "precio_usado": round(precio, 0),
        "monto_credito": round(monto, 0),
        "cuota_mensual": round(cuota, 2),
        "carga_ingreso": round(carga, 4),
        "prob_incumplir": round(prob, 4),
        "umbral_revision": UMBRAL_REVISION,
        "recomendacion": recomendacion(prob),
        "factores": factores_de_riesgo(carga, datos["atrasos_2_anios"],
                                       datos["antiguedad_laboral"], float(cliente["ratio_deuda"].iloc[0])),
        "proyeccion": {
            "precio_3_meses": round(v3, 0), "precio_6_meses": round(v6, 0),
            "variacion_6_meses_pct": round((v6 / precio - 1) * 100, 2),
        },
        "comision_estimada": round(precio * COMISION, 0),
        "segmento": {"numero": segmento, "perfil": perfil},  # perfil viene de SEGMENTOS
        "datos_hasta": "diciembre 2026",
    }


def catalogo():
    ruta = RAIZ / "datos" / "catalogo.json"
    inmuebles = json.loads(ruta.read_text(encoding="utf-8"))
    for inm in inmuebles:
        inm["precio_estimado"] = round(precio_estimado(inm), 0)
        inm["precio_m2_distrito"] = round(precio_m2(inm["distrito"], MES_ACTUAL), 0)
    return inmuebles
