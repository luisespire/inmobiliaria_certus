"""Pipeline de validacion: revisa todos los modelos y los segmentos con criterios explicitos.

Uso (desde la carpeta modelos/):
  python validar_pipeline.py                 # valida los modelos guardados (rapido, reproducible)
  python validar_pipeline.py --reentrenar    # entrena todo de nuevo y luego valida

Hace tres cosas:
  1. Comprueba las metricas guardadas contra criterios fijos (lineas base, techo teorico, piso de ruido).
  2. Carga cada modelo .joblib y predice sobre filas reales, para confirmar que sirve.
  3. Escribe salida/validacion.json y termina con codigo 1 si algun criterio "gate" falla.

Los criterios marcados como 'info' se reportan pero no bloquean (por ejemplo, el silhouette de K-Means,
que es un diagnostico).
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from modelos_comunes import (agregar_derivadas, agregar_estacionalidad,  # noqa: E402
                             agregar_tendencia_distrito, limpiar_cotizaciones)

SALIDA = AQUI / "salida"
DATOS = AQUI.parent / "datos"

resultados = []


def revisar(modelo, criterio, valor, condicion, tipo="gate"):
    """Registra un criterio. condicion es una funcion que recibe valor y devuelve bool."""
    ok = bool(condicion(valor))
    resultados.append({"modelo": modelo, "criterio": criterio, "valor": round(float(valor), 4),
                       "tipo": tipo, "ok": ok})


def leer(id_modelo):
    return json.loads((SALIDA / "metadata" / f"{id_modelo}.json").read_text(encoding="utf-8"))


def validar_ridge():
    m = leer("ridge_precio_m2")
    p, g = m["metricas"]["prueba"], m["graficos"]
    base = m["baseline"]["MAE_prueba"]
    piso = g["error_minimo_por_ruido_pct"]
    revisar("Ridge", "Error relativo en prueba <= piso de ruido + 0,5 pp", p["MAPE_pct"],
            lambda v: v <= piso + 0.5)
    revisar("Ridge", "MAE en prueba menor a 25 % de la línea base", p["MAE"] / base,
            lambda v: v < 0.25)
    revisar("Ridge", "R2 en prueba >= 0,95", p["R2"], lambda v: v >= 0.95)
    revisar("Ridge", "Proyección a 6 meses: error relativo <= 2 %",
            m["metricas"]["prueba_6_meses"]["MAPE_pct"], lambda v: v <= 2.0)


def validar_boosting():
    m = leer("boosting_precio")
    e, p = m["metricas"]["entrenamiento"], m["metricas"]["prueba"]
    base = m["baseline"]["MAE_prueba"]
    revisar("Boosting", "MAE en prueba menor a 25 % de la línea base", p["MAE"] / base,
            lambda v: v < 0.25)
    revisar("Boosting", "R2 en prueba >= 0,95", p["R2"], lambda v: v >= 0.95)
    revisar("Boosting", "Sobreajuste: MAE de prueba no supera 25 % al de entrenamiento",
            p["MAE"] / e["MAE"] - 1, lambda v: v <= 0.25)
    revisar("Boosting", "Predicciones con error menor a 10 % >= 90 %",
            m["graficos"]["errores"]["dentro_10_pct"], lambda v: v >= 90)


def validar_logistica():
    m = leer("logistica_incumplio")
    p = m["metricas"]["prueba"]
    g = m["graficos"]
    techo = g["auc_techo_teorico"]
    base_ll = m["baseline"]["logloss_prueba"]
    revisar("Logistica", "AUC en prueba >= techo teórico - 0,02", p["AUC"],
            lambda v: v >= techo - 0.02)
    revisar("Logistica", "Log-pérdida en prueba menor a la línea base", p["logloss"],
            lambda v: v < base_ll)
    top = g["deciles"]["datos"][0]["tasa_incumplio"] / g["deciles"]["tasa_base"]
    revisar("Logistica", "El 10 % más riesgoso incumple >= 2 veces el promedio", top,
            lambda v: v >= 2.0)
    cm = g["matriz_umbral_0_25"]
    total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
    revisar("Logistica", "La matriz de confusión suma el total de prueba", total,
            lambda v: v == m["n_prueba"])
    revisar("Logistica", "AUC de validación cruzada: desviación <= 0,02",
            m["metricas"]["validacion_cruzada_5"]["AUC_desv"], lambda v: v <= 0.02)


def validar_arbol():
    m = leer("arbol_decision_incumplio")
    p = m["metricas"]["prueba"]
    g = m["graficos"]
    techo = g["auc_techo_teorico"]
    base_ll = m["baseline"]["logloss_prueba"]
    revisar("Árbol de decisión", "AUC en prueba >= techo teórico - 0,05", p["AUC"],
            lambda v: v >= techo - 0.05)
    revisar("Árbol de decisión", "Log-pérdida en prueba menor a la línea base", p["logloss"],
            lambda v: v < base_ll)
    top = g["deciles"]["datos"][0]["tasa_incumplio"] / g["deciles"]["tasa_base"]
    revisar("Árbol de decisión", "El 10 % más riesgoso incumple >= 2 veces el promedio", top,
            lambda v: v >= 2.0)
    revisar("Árbol de decisión", "Reglas legibles: no más de 16 hojas", m["hojas"],
            lambda v: v <= 16)
    cm = g["matriz_umbral_0_25"]
    total = cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"]
    revisar("Árbol de decisión", "La matriz de confusión suma el total de prueba", total,
            lambda v: v == m["n_prueba"])
    revisar("Árbol de decisión", "AUC de validación cruzada: desviación <= 0,02",
            m["metricas"]["validacion_cruzada_5"]["AUC_desv"], lambda v: v <= 0.02)


def validar_segmentos():
    s = leer("segmentos_riesgo")
    inc = [x["incumplimiento_pct"] for x in s["segmentos"]]
    revisar("Segmentos de riesgo", "El incumplimiento real sube de A a B a C",
            inc[2] - inc[0], lambda v: inc[0] < inc[1] < inc[2])
    # Todo cliente debe quedar en A, B o C: la suma de los tres grupos es el total de filas
    total = len(pd.read_csv(DATOS / "cotizaciones.csv").dropna(subset=["precio_cierre", "incumplio"]))
    asignados = sum(x["n_clientes"] for x in s["segmentos"])
    revisar("Segmentos de riesgo", "A + B + C suman todos los clientes (sin excepciones)",
            asignados, lambda v: v == total)


def prueba_de_humo():
    """Carga cada modelo guardado y predice sobre filas reales: debe dar valores finitos."""
    mercado = agregar_tendencia_distrito(agregar_estacionalidad(pd.read_csv(DATOS / "mercado_mensual.csv")))
    cotizaciones = agregar_derivadas(limpiar_cotizaciones(pd.read_csv(DATOS / "cotizaciones.csv")))
    cotizaciones = cotizaciones.dropna(subset=["precio_cierre", "incumplio"]).head(50)

    casos = {
        "ridge_precio_m2": (mercado.head(50), leer("ridge_precio_m2")["variables"]),
        "boosting_precio": (cotizaciones, leer("boosting_precio")["variables"]),
        "logistica_incumplio": (cotizaciones, leer("logistica_incumplio")["variables"]),
        "arbol_decision_incumplio": (cotizaciones, leer("arbol_decision_incumplio")["variables"]),
    }
    for id_modelo, (datos, columnas) in casos.items():
        modelo = joblib.load(SALIDA / "modelos" / f"{id_modelo}.joblib")
        X = datos[columnas]
        if id_modelo in ("logistica_incumplio", "arbol_decision_incumplio"):
            pred = modelo.predict_proba(X)[:, 1]
        else:
            pred = modelo.predict(X)
        revisar(id_modelo, "Prueba de humo: predicciones finitas sobre 50 filas reales",
                float(np.isfinite(pred).mean()), lambda v: v == 1.0)


def main():
    if "--reentrenar" in sys.argv:
        print("Reentrenando todos los modelos...")
        import entrenar
        entrenar.main()

    validar_ridge()
    validar_boosting()
    validar_logistica()
    validar_arbol()
    validar_segmentos()
    prueba_de_humo()

    fallas = [r for r in resultados if r["tipo"] == "gate" and not r["ok"]]
    print(f"\n{'MODELO':<24}{'CRITERIO':<70}{'VALOR':>10}  RESULTADO")
    for r in resultados:
        estado = "OK" if r["ok"] else ("FALLA" if r["tipo"] == "gate" else "INFO")
        print(f"{r['modelo']:<24}{r['criterio']:<70}{r['valor']:>10}  {estado}")
    print(f"\nCriterios: {len(resultados)}. Fallas que bloquean: {len(fallas)}.")

    reporte = {"fecha": datetime.now().isoformat(timespec="seconds"),
               "criterios": resultados, "aprobado": not fallas}
    (SALIDA / "validacion.json").write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Reporte: salida/validacion.json")
    return 1 if fallas else 0


if __name__ == "__main__":
    sys.exit(main())
