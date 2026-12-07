"""Entrena los cuatro modelos de la inmobiliaria y guarda modelo, metadata y resumen.

Modelos:
  1. ridge_precio_m2       Ridge        -> precio por m2 del distrito, con tendencia propia por distrito
  2. boosting_precio       Boosting     -> precio de cierre del inmueble
  3. logistica_incumplio   Regresion logistica -> probabilidad de incumplir
  4. arbol_decision_incumplio  Arbol   -> reglas para identificar clientes que incumplen
  5. segmentos_riesgo      Regla        -> segmento A/B/C del cotizador, con incumplimiento real

Uso (desde la carpeta modelos/):  python entrenar.py
"""
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelos_comunes import (DISTRITOS, agregar_derivadas, agregar_estacionalidad,
                             agregar_tendencia_distrito, asignar_segmento_riesgo,
                             limpiar_cotizaciones)

SEMILLA = 42
AQUI = Path(__file__).resolve().parent
DATOS = AQUI.parent / "datos"
SALIDA = AQUI / "salida"
(SALIDA / "modelos").mkdir(parents=True, exist_ok=True)
(SALIDA / "metadata").mkdir(parents=True, exist_ok=True)


# ---------- utilidades ----------

def redondear(diccionario):
    return {k: round(float(v), 4) for k, v in diccionario.items()}


def a_lista(valores, decimales=2):
    """Lista de numeros lista para JSON (sin tipos de numpy)."""
    return np.round(np.asarray(valores, dtype=float), decimales).tolist()


def metricas_regresion(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    return redondear({
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
        "MAPE_pct": np.mean(np.abs(pred - y) / np.abs(y)) * 100,   # error relativo medio, en %
    })


def metricas_clasificacion(y, prob):
    pred = (prob >= 0.5).astype(int)
    return redondear({
        "exactitud": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "AUC": roc_auc_score(y, prob),
        "Brier": brier_score_loss(y, prob),
        "logloss": log_loss(y, prob),
    })


def techo_teorico_auc():
    """AUC maximo que se puede alcanzar con estas variables.

    Usa la regla con que se simularon los datos, SIN el azar final. No se usa para entrenar:
    es una referencia para juzgar el modelo.
    """
    ruta = DATOS / "cotizaciones_limpias_referencia.csv"
    if not ruta.exists():
        return None
    ref = agregar_derivadas(pd.read_csv(ruta))
    z = (-1.5 + 6.0 * (ref["carga"] - 0.35) + 2.0 * ref["ratio_deuda"]
         + 0.45 * ref["atrasos_2_anios"] - 0.06 * ref["antiguedad_laboral"])
    return round(float(roc_auc_score(ref["incumplio"], z)), 4)


def versiones():
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__}


def guardar(id_modelo, modelo, metadata):
    joblib.dump(modelo, SALIDA / "modelos" / f"{id_modelo}.joblib")
    metadata["archivo"] = f"modelos/{id_modelo}.joblib"
    metadata["fecha_entrenamiento"] = datetime.now().isoformat(timespec="seconds")
    metadata["versiones"] = versiones()
    metadata["semilla"] = SEMILLA
    with open(SALIDA / "metadata" / f"{id_modelo}.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"  guardado: {id_modelo}")


# ---------- 1. Ridge: proyeccion del precio por m2 ----------

def entrenar_ridge(mercado):
    inicio = time.time()
    corte = 26                                  # meses 0-25 para entrenar (70 %), 26-35 para probar (30 %)
    tendencias = [f"t_{d}" for d in DISTRITOS]  # una pendiente por distrito
    entradas_num = ["mes_index", "sen_mes", "cos_mes"] + tendencias
    columnas = entradas_num + ["distrito"]

    mercado = agregar_tendencia_distrito(mercado)
    tr = mercado[mercado.mes_index < corte]
    te = mercado[mercado.mes_index >= corte]

    prep = ColumnTransformer([
        ("num", StandardScaler(), entradas_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["distrito"]),
    ])
    # El precio crece de forma exponencial: se modela su logaritmo, donde la tendencia es una recta.
    # TransformedTargetRegressor vuelve a dejar la prediccion en soles por m2.
    pipe = TransformedTargetRegressor(
        regressor=Pipeline([("prep", prep), ("modelo", Ridge())]),
        func=np.log, inverse_func=np.exp)
    cv = KFold(5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(pipe, {"regressor__modelo__alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]},
                            cv=cv, scoring="neg_mean_absolute_error")
    busqueda.fit(tr[columnas], tr["precio_m2"])
    modelo = busqueda.best_estimator_

    y_tr, y_te = tr["precio_m2"], te["precio_m2"]
    p_tr = modelo.predict(tr[columnas])
    p_te = modelo.predict(te[columnas])
    horizonte_6m = te[te.mes_index <= corte + 5]          # primeros 6 meses de proyeccion
    p_6m = modelo.predict(horizonte_6m[columnas])
    cv_res = cross_validate(modelo, tr[columnas], y_tr, cv=cv,
                            scoring=["neg_mean_absolute_error", "r2"])

    # El modelo que se guarda (y que usa el cotizador para proyectar) se reentrena con los 36 meses:
    # asi la proyeccion parte del dato mas reciente. Las metricas de prueba siguen siendo las del
    # modelo entrenado solo con los meses 0-25, que nunca vio la prueba.
    modelo_final = clone(modelo).fit(mercado[columnas], mercado["precio_m2"])

    # Graficos: serie real vs. modelo en cada distrito (ajuste y prueba, y 6 meses de proyeccion).
    meses_datos = int(mercado.mes_index.max()) + 1
    total = meses_datos + 6
    rejilla = pd.DataFrame([{"distrito": d, "mes_index": m} for d in DISTRITOS for m in range(total)])
    rejilla = agregar_tendencia_distrito(agregar_estacionalidad(rejilla))
    rejilla["prueba"] = modelo.predict(rejilla[columnas])            # entrenado con meses 0-25
    rejilla["proyeccion"] = modelo_final.predict(rejilla[columnas])  # entrenado con meses 0-35
    real = mercado.set_index(["distrito", "mes_index"])["precio_m2"]
    series = {}
    for d in DISTRITOS:
        r = rejilla[rejilla.distrito == d].sort_values("mes_index")
        series[d] = {
            "real": [round(float(real[(d, m)]), 1) if (d, m) in real.index else None for m in range(total)],
            "modelo": a_lista(r["prueba"], 1),
            "proyeccion": a_lista(r["proyeccion"], 1),
        }
    error_dist = (te.assign(e=np.abs(p_te - y_te.values) / y_te.values * 100)
                  .groupby("distrito")["e"].mean())

    metadata = {
        "id": "ridge_precio_m2", "nombre": "Regresión Ridge", "familia": "Lineal",
        "tarea": "Regresión: precio por m² del distrito (proyección a 3 y 6 meses)",
        "objetivo": "precio_m2", "tabla": "mercado_mensual.csv",
        "variables": columnas,
        "split": f"temporal: meses 0-{corte - 1} entrenamiento, {corte}-35 prueba",
        "n_entrenamiento": len(tr), "n_prueba": len(te),
        "hiperparametros": {"alpha": busqueda.best_params_["regressor__modelo__alpha"]},
        "modelo_de_tendencia": "logaritmo del precio, con una pendiente por distrito (mes x distrito) y estacionalidad",
        "modelo_guardado": "reentrenado con los 36 meses; las metricas de prueba son del modelo de meses 0-25",
        "metricas": {
            "entrenamiento": metricas_regresion(y_tr, p_tr),
            "prueba": metricas_regresion(y_te, p_te),
            "prueba_6_meses": metricas_regresion(horizonte_6m["precio_m2"], p_6m),
            "validacion_cruzada_5": redondear({
                "MAE_media": -cv_res["test_neg_mean_absolute_error"].mean(),
                "MAE_desv": cv_res["test_neg_mean_absolute_error"].std(),
                "R2_media": cv_res["test_r2"].mean(),
                "R2_desv": cv_res["test_r2"].std(),
            }),
        },
        "baseline": {"descripcion": "predecir el promedio del entrenamiento (sin mirar el mes ni el distrito)",
                     "MAE_prueba": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 2)},
        "nota": "La validacion cruzada es aleatoria y solo sirve de referencia; "
                "la prueba temporal es la que mide la proyección.",
        "graficos": {
            "series": {"meses": list(range(total)), "meses_datos": meses_datos, "corte": corte,
                       "distritos": series},
            "error_por_distrito": {"distritos": error_dist.index.tolist(),
                                   "error_pct": a_lista(error_dist.values, 2)},
            # Si solo hubiera ruido mensual de 1 %, el error relativo medio seria 1 % x sqrt(2/pi) = 0,8 %.
            "error_minimo_por_ruido_pct": 0.8,
        },
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("ridge_precio_m2", modelo_final, metadata)
    return metadata


# ---------- 2. Boosting: precio de cierre del inmueble ----------

def entrenar_boosting(cotizaciones):
    inicio = time.time()
    numericas = ["m2", "habitaciones", "banos", "antiguedad_inmueble", "piso", "mes_index"]
    categoricas = ["distrito", "cochera"]
    columnas = numericas + categoricas
    X, y = cotizaciones[columnas], cotizaciones["precio_cierre"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEMILLA)

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numericas),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categoricas),
    ])
    pipe = Pipeline([("prep", prep), ("modelo", HistGradientBoostingRegressor(random_state=SEMILLA))])
    cv = KFold(5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(pipe, {
        "modelo__learning_rate": [0.02, 0.05, 0.1],
        "modelo__max_iter": [150, 300, 600],
        "modelo__max_leaf_nodes": [15, 31, 63],
    }, cv=cv, scoring="neg_mean_absolute_error")
    busqueda.fit(X_tr, y_tr)
    modelo = busqueda.best_estimator_
    cv_res = cross_validate(modelo, X_tr, y_tr, cv=cv, scoring=["neg_mean_absolute_error", "r2"])

    # Graficos: dispersion, distribucion del error porcentual e importancia de variables.
    p_te = modelo.predict(X_te)
    error_pct = (p_te - y_te.values) / y_te.values * 100
    conteo, bordes = np.histogram(np.clip(error_pct, -19.9, 19.9), bins=np.arange(-20, 21, 1))
    idx = np.random.default_rng(SEMILLA).choice(len(X_te), size=400, replace=False)
    imp = permutation_importance(modelo, X_te, y_te, n_repeats=5, random_state=SEMILLA,
                                 scoring="neg_mean_absolute_error")
    orden = pd.Series(imp.importances_mean, index=columnas).sort_values(ascending=False)

    metadata = {
        "id": "boosting_precio", "nombre": "Boosting (Gradient Boosting)", "familia": "Boosting",
        "tarea": "Regresión: precio de cierre del inmueble",
        "objetivo": "precio_cierre", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "aleatorio 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()},
        "metricas": {
            "entrenamiento": metricas_regresion(y_tr, modelo.predict(X_tr)),
            "prueba": metricas_regresion(y_te, p_te),
            "validacion_cruzada_5": redondear({
                "MAE_media": -cv_res["test_neg_mean_absolute_error"].mean(),
                "MAE_desv": cv_res["test_neg_mean_absolute_error"].std(),
                "R2_media": cv_res["test_r2"].mean(),
                "R2_desv": cv_res["test_r2"].std(),
            }),
        },
        "baseline": {"descripcion": "predecir el promedio del entrenamiento",
                     "MAE_prueba": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 2)},
        "graficos": {
            "dispersion": {"real": a_lista(y_te.values[idx], 0), "predicho": a_lista(p_te[idx], 0)},
            "errores": {"inicios": bordes[:-1].astype(int).tolist(), "conteo": conteo.tolist(),
                        "dentro_10_pct": round(float((np.abs(error_pct) <= 10).mean() * 100), 1)},
            "importancia": {"variables": orden.index.tolist(),
                            "aumento_error_soles": a_lista(orden.values, 0)},
        },
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("boosting_precio", modelo, metadata)
    return metadata


# ---------- 3. Regresion logistica: probabilidad de incumplir ----------

def entrenar_logistica(cotizaciones):
    inicio = time.time()
    columnas = ["ingreso_mensual", "deudas_mensuales", "antiguedad_laboral",
                "atrasos_2_anios", "plazo_anios", "cuota_mensual", "carga", "ratio_deuda"]
    X, y = cotizaciones[columnas], cotizaciones["incumplio"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEMILLA, stratify=y)

    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("esc", StandardScaler()),
                     ("modelo", LogisticRegression(max_iter=3000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    # Se elige C por log-perdida: el cotizador usa la probabilidad con un umbral, asi que importa
    # que la probabilidad este bien calibrada, no solo que ordene bien.
    busqueda = GridSearchCV(pipe, {"modelo__C": [0.001, 0.01, 0.1, 1, 10]}, cv=cv,
                            scoring="neg_log_loss")
    busqueda.fit(X_tr, y_tr)
    modelo = busqueda.best_estimator_
    cv_res = cross_validate(modelo, X_tr, y_tr, cv=cv, scoring=["roc_auc", "recall", "f1"])
    coeficientes = dict(zip(columnas, modelo.named_steps["modelo"].coef_[0].round(4).tolist()))

    prob_tr = modelo.predict_proba(X_tr)[:, 1]
    prob_te = modelo.predict_proba(X_te)[:, 1]
    positivos = y_te.values == 1

    # Curva ROC y matriz de confusion con el umbral del cotizador (0,25)
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    puntos = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    tn, fp, fn, tp = confusion_matrix(y_te, (prob_te >= 0.25).astype(int)).ravel()

    # Deciles de riesgo: que tan mas incumplidores hay en el 10 % mas riesgoso
    deciles = []
    for i, parte in enumerate(np.array_split(np.argsort(-prob_te), 10), start=1):
        deciles.append({"decil": i, "tasa_incumplio": round(float(y_te.values[parte].mean()), 4),
                        "prob_media": round(float(prob_te[parte].mean()), 4), "casos": int(len(parte))})

    # Compromiso entre umbrales: que pasa si el cotizador marca mas o menos solicitudes
    umbrales = []
    for u in np.round(np.arange(0.025, 0.61, 0.025), 3):      # incluye 0,25 (cotizador) y 0,5
        marcado = prob_te >= u
        detectados = int((marcado & positivos).sum())
        umbrales.append({"umbral": float(u),
                         "marcados_pct": round(float(marcado.mean()) * 100, 1),
                         "detectados_pct": round(detectados / positivos.sum() * 100, 1),
                         "precision_pct": round(detectados / max(int(marcado.sum()), 1) * 100, 1)})

    metadata = {
        "id": "logistica_incumplio", "nombre": "Regresión logística", "familia": "Lineal (clasificador)",
        "tarea": "Clasificación: probabilidad de que el cliente incumpla",
        "objetivo": "incumplio (0 o 1)", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "estratificado 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {"C": busqueda.best_params_["modelo__C"], "penalizacion": "l2"},
        "coeficientes_estandarizados": coeficientes,
        "metricas": {
            "entrenamiento": metricas_clasificacion(y_tr, prob_tr),
            "prueba": metricas_clasificacion(y_te, prob_te),
            "validacion_cruzada_5": redondear({
                "AUC_media": cv_res["test_roc_auc"].mean(), "AUC_desv": cv_res["test_roc_auc"].std(),
                "recall_media": cv_res["test_recall"].mean(), "F1_media": cv_res["test_f1"].mean(),
            }),
        },
        "baseline": {"descripcion": "predecir siempre la clase mayoritaria (no incumplir)",
                     "exactitud_prueba": round(float(1 - y_te.mean()), 4),
                     "logloss_prueba": round(float(log_loss(y_te, np.full(len(y_te), y_tr.mean()))), 4)},
        "graficos": {
            "roc": {
                "fpr": a_lista(fpr[puntos], 4),
                "tpr": a_lista(tpr[puntos], 4),
                "umbral": {"valor": 0.25, "fpr": round(fp / (fp + tn), 4), "tpr": round(tp / (tp + fn), 4)},
            },
            "matriz_umbral_0_25": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "deciles": {"tasa_base": round(float(y_te.mean()), 4), "datos": deciles},
            "umbrales": {"valores": umbrales, "elegido": 0.25},
            "auc_techo_teorico": techo_teorico_auc(),
        },
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("logistica_incumplio", modelo, metadata)
    return metadata


# ---------- 4. Arbol de decision: reglas para incumplir ----------

ETIQUETAS_VARIABLES = {
    "ingreso_mensual": "ingreso mensual", "deudas_mensuales": "deudas mensuales",
    "antiguedad_laboral": "antigüedad laboral", "atrasos_2_anios": "atrasos en 2 años",
    "plazo_anios": "plazo", "cuota_mensual": "cuota", "carga": "carga (cuota/ingreso)",
    "ratio_deuda": "ratio de deuda",
}


def graficos_clasificacion(y_te, prob_te):
    """Curva ROC, matriz con el umbral 0,25, deciles de riesgo y compromiso entre umbrales."""
    positivos = y_te.values == 1
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    puntos = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
    tn, fp, fn, tp = confusion_matrix(y_te, (prob_te >= 0.25).astype(int)).ravel()
    deciles = []
    for i, parte in enumerate(np.array_split(np.argsort(-prob_te), 10), start=1):
        deciles.append({"decil": i, "tasa_incumplio": round(float(y_te.values[parte].mean()), 4),
                        "prob_media": round(float(prob_te[parte].mean()), 4), "casos": int(len(parte))})
    umbrales = []
    for u in np.round(np.arange(0.025, 0.61, 0.025), 3):
        marcado = prob_te >= u
        detectados = int((marcado & positivos).sum())
        umbrales.append({"umbral": float(u),
                         "marcados_pct": round(float(marcado.mean()) * 100, 1),
                         "detectados_pct": round(detectados / positivos.sum() * 100, 1),
                         "precision_pct": round(detectados / max(int(marcado.sum()), 1) * 100, 1)})
    return {
        "roc": {"fpr": a_lista(fpr[puntos], 4), "tpr": a_lista(tpr[puntos], 4),
                "umbral": {"valor": 0.25, "fpr": round(fp / (fp + tn), 4), "tpr": round(tp / (tp + fn), 4)}},
        "matriz_umbral_0_25": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "deciles": {"tasa_base": round(float(y_te.mean()), 4), "datos": deciles},
        "umbrales": {"valores": umbrales, "elegido": 0.25},
    }


def entrenar_arbol(cotizaciones):
    inicio = time.time()
    columnas = ["ingreso_mensual", "deudas_mensuales", "antiguedad_laboral",
                "atrasos_2_anios", "plazo_anios", "cuota_mensual", "carga", "ratio_deuda"]
    X, y = cotizaciones[columnas], cotizaciones["incumplio"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=SEMILLA, stratify=y)

    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("modelo", DecisionTreeClassifier(random_state=SEMILLA))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    # Profundidad maxima 4 (hasta 16 hojas): con mas niveles las reglas dejan de leerse en clase.
    busqueda = GridSearchCV(pipe, {"modelo__max_depth": [2, 3, 4],
                                   "modelo__min_samples_leaf": [50, 100, 200, 400]},
                            cv=cv, scoring="neg_log_loss")
    busqueda.fit(X_tr, y_tr)
    modelo = busqueda.best_estimator_
    cv_res = cross_validate(modelo, X_tr, y_tr, cv=cv, scoring=["roc_auc", "recall", "f1"])
    arbol = modelo.named_steps["modelo"]
    reglas = export_text(arbol, feature_names=[ETIQUETAS_VARIABLES[c] for c in columnas], decimals=3)
    importancia = dict(zip(columnas, arbol.feature_importances_.round(4).tolist()))

    # Como en el cuaderno de clase: se ajusta la profundidad mirando la VALIDACION (parte del
    # entrenamiento), nunca la prueba. Se muestra cuando el arbol empieza a memorizar.
    Xa, Xv, ya, yv = train_test_split(X_tr, y_tr, test_size=0.3, random_state=SEMILLA, stratify=y_tr)

    def arbol_con(**params):
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("modelo", DecisionTreeClassifier(random_state=SEMILLA, **params))]).fit(Xa, ya)

    curva = []
    for d in range(1, 16):
        m = arbol_con(max_depth=d)
        curva.append({"profundidad": d,
                      "AUC_entrenamiento": round(float(roc_auc_score(ya, m.predict_proba(Xa)[:, 1])), 4),
                      "AUC_validacion": round(float(roc_auc_score(yv, m.predict_proba(Xv)[:, 1])), 4),
                      "hojas": int(m.named_steps["modelo"].get_n_leaves())})
    configuraciones = {"Sin límites (memoriza)": {}, "Profundidad 4": {"max_depth": 4},
                       "Profundidad 4 + clase balanceada": {"max_depth": 4, "class_weight": "balanced"}}
    comparacion = []
    for nombre, params in configuraciones.items():
        m = arbol_con(**params)
        prob_v = m.predict_proba(Xv)[:, 1]
        marcados = prob_v >= 0.25
        comparacion.append({"configuracion": nombre,
                            "AUC_entrenamiento": round(float(roc_auc_score(ya, m.predict_proba(Xa)[:, 1])), 4),
                            "AUC_validacion": round(float(roc_auc_score(yv, prob_v)), 4),
                            "recall_umbral_025": round(float((marcados & (yv.values == 1)).sum() / (yv.values == 1).sum()), 4),
                            "hojas": int(m.named_steps["modelo"].get_n_leaves())})

    prob_tr = modelo.predict_proba(X_tr)[:, 1]
    prob_te = modelo.predict_proba(X_te)[:, 1]
    graficos = graficos_clasificacion(y_te, prob_te)

    metadata = {
        "id": "arbol_decision_incumplio", "nombre": "Árbol de decisión", "familia": "Árboles (clasificador con reglas)",
        "tarea": "Clasificación: reglas para identificar clientes que incumplen",
        "objetivo": "incumplio (0 o 1)", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "estratificado 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {"max_depth": busqueda.best_params_["modelo__max_depth"],
                            "min_samples_leaf": busqueda.best_params_["modelo__min_samples_leaf"]},
        "hojas": int(arbol.get_n_leaves()),
        "importancia_variables": importancia,
        "reglas": reglas,
        "experimento_profundidad": {"curva": curva, "elegida": int(busqueda.best_params_["modelo__max_depth"])},
        "comparacion_validacion": comparacion,
        "metricas": {
            "entrenamiento": metricas_clasificacion(y_tr, prob_tr),
            "prueba": metricas_clasificacion(y_te, prob_te),
            "validacion_cruzada_5": redondear({
                "AUC_media": cv_res["test_roc_auc"].mean(), "AUC_desv": cv_res["test_roc_auc"].std(),
                "recall_media": cv_res["test_recall"].mean(), "F1_media": cv_res["test_f1"].mean(),
            }),
        },
        "baseline": {"descripcion": "predecir siempre la clase mayoritaria (no incumplir)",
                     "exactitud_prueba": round(float(1 - y_te.mean()), 4),
                     "logloss_prueba": round(float(log_loss(y_te, np.full(len(y_te), y_tr.mean()))), 4)},
        "graficos": {**graficos, "auc_techo_teorico": techo_teorico_auc()},
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("arbol_decision_incumplio", modelo, metadata)
    return metadata


# ---------- 5. Segmentos de riesgo por regla de negocio ----------

NOMBRES_SEGMENTO = {"A": "Riesgo bajo", "B": "Riesgo medio", "C": "Riesgo alto"}
REGLAS_SEGMENTO = {
    "A": "Cuota de hasta 25 % del ingreso y sin atrasos",
    "B": "Cuota de más de 25 % hasta 35 %, o un atraso",
    "C": "Cuota de más de 35 %, o dos o más atrasos",
}


def entrenar_segmentos_riesgo(cotizaciones):
    """No es un modelo que aprende: es la regla que usa el cotizador, con sus cifras reales.

    La regla depende de carga y atrasos, que son las variables que mas pesan en el
    incumplimiento; por eso los segmentos ordenan el riesgo. Se reporta cuanto
    incumplen de verdad para comprobarlo.
    """
    # Clientes sin ingreso registrado: se completa con la mediana del ingreso y se recalcula la carga.
    faltan_ingreso = int(cotizaciones["ingreso_mensual"].isna().sum())
    mediana_ingreso = float(cotizaciones["ingreso_mensual"].median())
    completo = agregar_derivadas(
        cotizaciones.assign(ingreso_mensual=cotizaciones["ingreso_mensual"].fillna(mediana_ingreso)))
    datos = completo.assign(segmento=asignar_segmento_riesgo(completo))
    total = len(datos)
    segmentos = []
    for s in ["A", "B", "C"]:
        g = datos[datos.segmento == s]
        segmentos.append({
            "segmento": s, "nombre": NOMBRES_SEGMENTO[s], "regla": REGLAS_SEGMENTO[s],
            "n_clientes": int(len(g)),
            "porcentaje_clientes": round(len(g) / total * 100, 1),
            "incumplimiento_pct": round(float(g["incumplio"].mean()) * 100, 1),
            "carga_media_pct": round(float(g["carga"].mean()) * 100, 1),
            "ingreso_mediano": round(float(g["ingreso_mensual"].median()), 0),
        })
    resultado = {
        "id": "segmentos_riesgo",
        "tarea": "Segmento de riesgo del cliente por regla de negocio (A, B, C)",
        "tipo": "regla de negocio (no aprendida por algoritmo)",
        "variables": ["carga", "atrasos_2_anios"],
        "reglas": {"C": "carga > 35 % o atrasos >= 2", "B": "carga > 25 % o atrasos == 1",
                   "A": "resto de casos"},
        "ingreso_completado": {"clientes": faltan_ingreso, "mediana_usada": round(mediana_ingreso, 0)},
        "segmentos": segmentos,
        "nota": "Los segmentos no salen de un algoritmo: la regla se fija con los límites del "
                "negocio (25 % y 35 % de cuota sobre ingreso, y los atrasos). A los clientes sin "
                "ingreso registrado se les completa el ingreso con la mediana. Se comprueba que el "
                "incumplimiento real sube de A a C.",
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
    }
    with open(SALIDA / "metadata" / "segmentos_riesgo.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    return resultado


# ---------- flujo principal ----------

def main():
    print("Cargando datos...")
    mercado = agregar_estacionalidad(pd.read_csv(DATOS / "mercado_mensual.csv"))
    cotizaciones = pd.read_csv(DATOS / "cotizaciones.csv")
    cotizaciones = agregar_derivadas(limpiar_cotizaciones(cotizaciones))
    cotizaciones = cotizaciones.dropna(subset=["precio_cierre", "incumplio"])
    print(f"  cotizaciones limpias: {len(cotizaciones)} filas")

    print("Entrenando modelos...")
    resultados = [
        entrenar_ridge(mercado),
        entrenar_boosting(cotizaciones),
        entrenar_logistica(cotizaciones),
        entrenar_arbol(cotizaciones),
    ]
    segmentos = entrenar_segmentos_riesgo(cotizaciones)
    for s in segmentos["segmentos"]:
        print(f"  segmento {s['segmento']}: {s['n_clientes']} clientes, incumplimiento {s['incumplimiento_pct']} %")

    resumen = {r["id"]: {"nombre": r["nombre"], "tarea": r["tarea"],
                         "prueba": r["metricas"].get("prueba", {})} for r in resultados}
    with open(SALIDA / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print("Listo. Resumen en salida/resumen.json")


if __name__ == "__main__":
    main()
