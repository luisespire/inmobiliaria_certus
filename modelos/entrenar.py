"""Entrena los cuatro modelos de la inmobiliaria y guarda modelo, metadata y resumen.

Modelos:
  1. ridge_precio_m2       Ridge        -> precio por m2 del distrito, proyeccion temporal
  2. boosting_precio       Boosting     -> precio de cierre del inmueble
  3. logistica_incumplio   Regresion logistica -> probabilidad de incumplir
  4. kmeans_segmentos      K-Means      -> segmentos de clientes (sin objetivo)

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
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score,
                             r2_score, recall_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelos_comunes import agregar_derivadas, agregar_estacionalidad, limpiar_cotizaciones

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
    return redondear({
        "MAE": mean_absolute_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "R2": r2_score(y, pred),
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
    })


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
    columnas = ["mes_index", "sen_mes", "cos_mes", "distrito"]
    corte = 26                                  # meses 0-25 para entrenar (70 %), 26-35 para probar (30 %)
    tr = mercado[mercado.mes_index < corte]
    te = mercado[mercado.mes_index >= corte]

    prep = ColumnTransformer([
        ("num", StandardScaler(), ["mes_index", "sen_mes", "cos_mes"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["distrito"]),
    ])
    pipe = Pipeline([("prep", prep), ("modelo", Ridge())])
    cv = KFold(5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(pipe, {"modelo__alpha": [0.01, 0.1, 1, 10, 100]},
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

    # Graficos: promedio mensual real vs. modelo, y dispersion en prueba.
    serie = pd.concat([tr.assign(prediccion=p_tr), te.assign(prediccion=p_te)]) \
        .groupby("mes_index")[["precio_m2", "prediccion"]].mean()
    muestra_te = te.assign(prediccion=p_te).sample(min(300, len(te)), random_state=SEMILLA)
    graficos = {
        "serie_mensual": {
            "titulo": "Precio por m² promedio de todos los distritos",
            "meses": serie.index.astype(int).tolist(),
            "real": a_lista(serie["precio_m2"], 1),
            "predicho": a_lista(serie["prediccion"], 1),
            "corte": corte,
        },
        "dispersion": {
            "titulo": "Precio por m² en prueba: real vs. predicho",
            "real": a_lista(muestra_te["precio_m2"], 1),
            "predicho": a_lista(muestra_te["prediccion"], 1),
        },
    }

    metadata = {
        "id": "ridge_precio_m2", "nombre": "Regresion Ridge", "familia": "Lineal",
        "tarea": "Regresion: precio por m2 del distrito (proyeccion a 3 y 6 meses)",
        "objetivo": "precio_m2", "tabla": "mercado_mensual.csv",
        "variables": columnas,
        "split": f"temporal: meses 0-{corte - 1} entrenamiento, {corte}-35 prueba",
        "n_entrenamiento": len(tr), "n_prueba": len(te),
        "hiperparametros": {"alpha": busqueda.best_params_["modelo__alpha"]},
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
        "baseline": {"descripcion": "predecir el promedio del entrenamiento",
                     "MAE_prueba": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 2)},
        "nota": "La validacion cruzada es aleatoria y solo sirve de referencia; "
                "la prueba temporal es la que mide la proyeccion.",
        "graficos": graficos,
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("ridge_precio_m2", modelo, metadata)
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
        "modelo__learning_rate": [0.05, 0.1],
        "modelo__max_iter": [150, 300],
        "modelo__max_leaf_nodes": [15, 31],
    }, cv=cv, scoring="neg_mean_absolute_error")
    busqueda.fit(X_tr, y_tr)
    modelo = busqueda.best_estimator_
    cv_res = cross_validate(modelo, X_tr, y_tr, cv=cv, scoring=["neg_mean_absolute_error", "r2"])

    p_te = modelo.predict(X_te)
    idx = np.random.default_rng(SEMILLA).choice(len(X_te), size=400, replace=False)
    graficos = {
        "dispersion": {
            "titulo": "Precio de cierre en prueba: real vs. predicho",
            "real": a_lista(y_te.values[idx], 0),
            "predicho": a_lista(p_te[idx], 0),
        },
    }

    metadata = {
        "id": "boosting_precio", "nombre": "Boosting (Gradient Boosting)", "familia": "Boosting",
        "tarea": "Regresion: precio de cierre del inmueble",
        "objetivo": "precio_cierre", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "aleatorio 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()},
        "metricas": {
            "entrenamiento": metricas_regresion(y_tr, modelo.predict(X_tr)),
            "prueba": metricas_regresion(y_te, modelo.predict(X_te)),
            "validacion_cruzada_5": redondear({
                "MAE_media": -cv_res["test_neg_mean_absolute_error"].mean(),
                "MAE_desv": cv_res["test_neg_mean_absolute_error"].std(),
                "R2_media": cv_res["test_r2"].mean(),
                "R2_desv": cv_res["test_r2"].std(),
            }),
        },
        "baseline": {"descripcion": "predecir el promedio del entrenamiento",
                     "MAE_prueba": round(float(mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))), 2)},
        "graficos": graficos,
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
                     ("modelo", LogisticRegression(max_iter=2000))])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    busqueda = GridSearchCV(pipe, {"modelo__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="roc_auc")
    busqueda.fit(X_tr, y_tr)
    modelo = busqueda.best_estimator_
    cv_res = cross_validate(modelo, X_tr, y_tr, cv=cv, scoring=["roc_auc", "recall", "f1"])
    coeficientes = dict(zip(columnas, modelo.named_steps["modelo"].coef_[0].round(4).tolist()))

    prob_te = modelo.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, prob_te)
    puntos = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))   # ~80 puntos bastan para la curva
    tn, fp, fn, tp = confusion_matrix(y_te, (prob_te >= 0.25).astype(int)).ravel()
    graficos = {
        "roc": {
            "titulo": "Curva ROC en prueba",
            "fpr": a_lista(fpr[puntos], 4),
            "tpr": a_lista(tpr[puntos], 4),
            "umbral": {"valor": 0.25, "fpr": round(fp / (fp + tn), 4), "tpr": round(tp / (tp + fn), 4)},
        },
        "matriz_umbral_0_25": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    metadata = {
        "id": "logistica_incumplio", "nombre": "Regresion logistica", "familia": "Lineal (clasificador)",
        "tarea": "Clasificacion: probabilidad de que el cliente incumpla",
        "objetivo": "incumplio (0 o 1)", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "estratificado 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {"C": busqueda.best_params_["modelo__C"], "penalizacion": "l2"},
        "coeficientes_estandarizados": coeficientes,
        "metricas": {
            "entrenamiento": metricas_clasificacion(y_tr, modelo.predict_proba(X_tr)[:, 1]),
            "prueba": metricas_clasificacion(y_te, modelo.predict_proba(X_te)[:, 1]),
            "validacion_cruzada_5": redondear({
                "AUC_media": cv_res["test_roc_auc"].mean(), "AUC_desv": cv_res["test_roc_auc"].std(),
                "recall_media": cv_res["test_recall"].mean(), "F1_media": cv_res["test_f1"].mean(),
            }),
        },
        "baseline": {"descripcion": "predecir siempre la clase mayoritaria (no incumplir)",
                     "exactitud_prueba": round(float(1 - y_te.mean()), 4)},
        "graficos": graficos,
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("logistica_incumplio", modelo, metadata)
    return metadata


# ---------- 4. K-Means: segmentos de clientes ----------

def entrenar_kmeans(cotizaciones):
    inicio = time.time()
    columnas = ["ingreso_mensual", "ratio_deuda", "antiguedad_laboral", "atrasos_2_anios", "carga"]
    X = cotizaciones[columnas]
    X_tr, X_te = train_test_split(X, test_size=0.3, random_state=SEMILLA)

    prep = Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler())])
    Xs_tr = prep.fit_transform(X_tr)
    Xs_te = prep.transform(X_te)

    rng = np.random.default_rng(SEMILLA)
    muestra = rng.choice(len(Xs_tr), size=4000, replace=False)
    curva = {}
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(Xs_tr)
        curva[k] = round(float(silhouette_score(Xs_tr[muestra], km_k.labels_[muestra])), 4)
    k_optimo = max(curva, key=curva.get)

    km = KMeans(n_clusters=k_optimo, n_init=10, random_state=SEMILLA).fit(Xs_tr)
    etiquetas_te = km.predict(Xs_te)
    muestra_te = rng.choice(len(Xs_te), size=min(4000, len(Xs_te)), replace=False)
    sil_te = silhouette_score(Xs_te[muestra_te], etiquetas_te[muestra_te])

    perfil = X_tr.assign(segmento=km.labels_).groupby("segmento")[columnas].mean().round(2)
    tamanos = pd.Series(km.labels_).value_counts().sort_index()
    perfil["n_clientes"] = tamanos.values
    modelo = Pipeline([("prep", prep), ("modelo", km)])

    seg_muestra = X_tr.assign(segmento=km.labels_).dropna(subset=["ingreso_mensual", "carga"]) \
        .sample(800, random_state=SEMILLA)
    graficos = {
        "silueta_por_k": {
            "titulo": "Calidad de la segmentacion según la cantidad de segmentos",
            "k": list(curva.keys()),
            "silueta": list(curva.values()),
            "elegido": int(k_optimo),
        },
        "dispersion": {
            "titulo": "Clientes por segmento: ingreso vs. cuota sobre ingreso",
            "x": a_lista(seg_muestra["ingreso_mensual"], 0),
            "y": a_lista(seg_muestra["carga"], 3),
            "segmento": seg_muestra["segmento"].astype(int).tolist(),
        },
    }

    metadata = {
        "id": "kmeans_segmentos", "nombre": "K-Means", "familia": "Clustering (sin objetivo)",
        "tarea": "Segmentacion de clientes por perfil financiero",
        "objetivo": "ninguno (no supervisado)", "tabla": "cotizaciones.csv",
        "variables": columnas,
        "split": "aleatorio 70/30 (semilla 42)",
        "n_entrenamiento": len(X_tr), "n_prueba": len(X_te),
        "hiperparametros": {"n_clusters": int(k_optimo), "n_init": 10},
        "seleccion_k": {"criterio": "silhouette maximo sobre una muestra", "curva": curva},
        "metricas": {
            "entrenamiento": redondear({"silhouette": curva[k_optimo],
                                        "inercia_por_muestra": -km.score(Xs_tr) / len(Xs_tr)}),
            "prueba": redondear({"silhouette": sil_te,
                                 "inercia_por_muestra": -km.score(Xs_te) / len(Xs_te)}),
        },
        "perfil_segmentos": perfil.reset_index().to_dict(orient="records"),
        "graficos": graficos,
        "nota": "No hay error de prueba estandar en clustering: se reporta silhouette e inercia.",
        "tiempo_entrenamiento_s": round(time.time() - inicio, 2),
    }
    guardar("kmeans_segmentos", modelo, metadata)
    return metadata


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
        entrenar_kmeans(cotizaciones),
    ]

    resumen = {r["id"]: {"nombre": r["nombre"], "tarea": r["tarea"],
                         "prueba": r["metricas"].get("prueba", {})} for r in resultados}
    with open(SALIDA / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print("Listo. Resumen en salida/resumen.json")


if __name__ == "__main__":
    main()
