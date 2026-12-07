"""Genera las figuras de la pagina de modelos con matplotlib (carpeta web/graficos/).

No entrena nada: lee salida/metadata/*.json y el arbol guardado. Para cambiar un grafico,
edita este archivo y vuelve a correr:   python graficos.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from sklearn.tree import plot_tree  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
SALIDA = AQUI / "salida"
DESTINO = RAIZ / "web" / "graficos"
sys.path.insert(0, str(AQUI))
from entrenar import ETIQUETAS_VARIABLES  # noqa: E402

AZUL, ORO, ROJO, VERDE, GRIS = "#14213d", "#b8862a", "#9f3a38", "#2f855a", "#94a3b8"
NOMBRE_MES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
NOMBRES = {
    "m2": "Superficie (m²)", "habitaciones": "Habitaciones", "banos": "Baños",
    "antiguedad_inmueble": "Antigüedad del inmueble", "piso": "Piso", "mes_index": "Mes de la venta",
    "distrito": "Distrito", "cochera": "Cochera", "ingreso_mensual": "Ingreso mensual",
    "deudas_mensuales": "Deudas mensuales", "antiguedad_laboral": "Antigüedad laboral",
    "atrasos_2_anios": "Atrasos (2 años)", "plazo_anios": "Plazo (años)", "cuota_mensual": "Cuota mensual",
    "carga": "Carga (cuota / ingreso)", "ratio_deuda": "Ratio de deuda",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlecolor": AZUL, "axes.labelcolor": "#2d3748", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#5f6b7a", "xtick.color": "#2d3748",
    "ytick.color": "#2d3748", "legend.frameon": False, "figure.facecolor": "white",
})


def guardar(fig, nombre):
    DESTINO.mkdir(parents=True, exist_ok=True)
    fig.savefig(DESTINO / nombre, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ", nombre)


def leer(id_modelo):
    return json.loads((SALIDA / "metadata" / f"{id_modelo}.json").read_text(encoding="utf-8"))


def miles_soles(x, _):
    return f"S/ {x / 1000:,.0f} mil"


def porcentaje(x, _):
    return f"{x:g} %"


# ---------- Ridge: precio por m2 ----------

def ridge(m):
    S = m["graficos"]["series"]
    meses = np.array(S["meses"])
    corte = S["corte"]
    fig, ejes = plt.subplots(2, 4, figsize=(16, 8), sharex=True)
    for ax, (distrito, D) in zip(ejes.flat, S["distritos"].items()):
        real = np.array([np.nan if v is None else v for v in D["real"]], dtype=float)
        ax.scatter(meses, real, s=9, color=AZUL, zorder=3, label="Real")
        ax.plot(meses, D["modelo"], color=ORO, lw=1.8, label="Modelo")
        ax.plot(meses[36:], D["proyeccion"][36:], color=VERDE, lw=2, ls="--", label="Proyección")
        ax.axvline(corte - 0.5, color=GRIS, ls=":", lw=1.2)
        ax.axvline(35.5, color=GRIS, ls=":", lw=1.2)
        ax.set_title(distrito, fontsize=12)
        ax.set_xticks([0, 12, 24, 36])
        ax.set_xticklabels(["ene 24", "ene 25", "ene 26", "ene 27"], fontsize=9)
    for ax in ejes[:, 0]:
        ax.set_ylabel("S/ por m²")
    handles, labels = ejes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Precio por m² de cada distrito: real, modelo y proyección", y=1.07, fontsize=15, color=AZUL)
    fig.text(0.5, -0.01, "Línea punteada vertical: inicio de la prueba (mes 26) y fin de los datos (mes 36).",
             ha="center", fontsize=10, color="#5f6b7a")
    guardar(fig, "ridge_series.png")


def ridge_error(m):
    E = m["graficos"]["error_por_distrito"]
    orden = sorted(zip(E["distritos"], E["error_pct"]), key=lambda par: par[1])
    piso = m["graficos"]["error_minimo_por_ruido_pct"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh([d for d, _ in orden], [v for _, v in orden], color=AZUL, height=0.6)
    for i, (_, v) in enumerate(orden):
        ax.text(v + 0.03, i, f"{v:.2f} %", va="center", fontsize=10)
    ax.axvline(piso, color=ROJO, ls="--", lw=1.8)
    ax.text(piso + 0.03, len(orden) - 0.4, f"piso por ruido del mercado ({piso:.1f} %)", color=ROJO, fontsize=10)
    ax.set_xlabel("Error relativo medio en prueba (%)")
    ax.set_title("Error por distrito en los meses de prueba")
    guardar(fig, "ridge_error.png")


# ---------- Boosting: precio de cierre ----------

def boosting_dispersion(m):
    D = m["graficos"]["dispersion"]
    real, pred = np.array(D["real"]), np.array(D["predicho"])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(real, pred, s=10, alpha=0.35, color=AZUL, edgecolor="none")
    lim = [min(real.min(), pred.min()), max(real.max(), pred.max())]
    ax.plot(lim, lim, color=ORO, lw=2, label="Predicción perfecta")
    ax.xaxis.set_major_formatter(FuncFormatter(miles_soles))
    ax.yaxis.set_major_formatter(FuncFormatter(miles_soles))
    ax.set_xlabel("Precio de cierre real")
    ax.set_ylabel("Precio estimado por el modelo")
    ax.set_title("Estimado contra real (muestra de prueba)")
    ax.legend(loc="upper left")
    guardar(fig, "boosting_dispersion.png")


def boosting_errores(m):
    E = m["graficos"]["errores"]
    inicios, conteo = np.array(E["inicios"]), np.array(E["conteo"])
    ancho = inicios[1] - inicios[0] if len(inicios) > 1 else 1
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colores = [VERDE if abs(i + ancho / 2) <= 10 else GRIS for i in inicios]
    ax.bar(inicios, conteo, width=ancho * 0.95, align="edge", color=colores)
    ax.axvline(-10, color=ORO, ls="--", lw=1.6)
    ax.axvline(10, color=ORO, ls="--", lw=1.6)
    ax.set_xlabel("Error porcentual de la predicción (%)")
    ax.set_ylabel("Número de inmuebles")
    ax.set_title(f"{E['dentro_10_pct']:.1f} % de las predicciones tienen error menor a 10 % (verde)")
    guardar(fig, "boosting_errores.png")


def boosting_importancia(m):
    I = m["graficos"]["importancia"]
    variables = [NOMBRES.get(v, v) for v in I["variables"]]
    valores = I["aumento_error_soles"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(variables[::-1], valores[::-1], color=AZUL, height=0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"S/ {x:,.0f}"))
    ax.set_xlabel("Aumento del error medio si se desordena la variable (S/)")
    ax.set_title("Qué variables pesan más en el precio estimado")
    guardar(fig, "boosting_importancia.png")


# ---------- Clasificadores: regresion logistica y arbol ----------

def clasificacion(m, prefijo):
    g = m["graficos"]
    p = m["metricas"]["prueba"]
    R = g["roc"]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot(R["fpr"], R["tpr"], color=AZUL, lw=2.5, label="Modelo")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", label="Azar")
    ax.scatter([R["umbral"]["fpr"]], [R["umbral"]["tpr"]], s=110, color=ORO, zorder=4, label="Umbral 0,25")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Falsas alarmas (tasa)")
    ax.set_ylabel("Incumplidores detectados (tasa)")
    ax.set_title(f"Curva ROC: AUC {p['AUC']:.2f} (máximo posible {g['auc_techo_teorico']:.2f})")
    ax.legend(loc="lower right")
    guardar(fig, f"{prefijo}_roc.png")

    dec = g["deciles"]["datos"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    tonos = plt.cm.Reds(np.linspace(0.85, 0.3, len(dec)))
    barras = ax.bar([str(d["decil"]) for d in dec], [d["tasa_incumplio"] * 100 for d in dec], color=tonos)
    ax.axhline(g["deciles"]["tasa_base"] * 100, color=ORO, ls="--", lw=2, label="Promedio general")
    for b, d in zip(barras, dec):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{d['tasa_incumplio'] * 100:.1f}",
                ha="center", fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(porcentaje))
    ax.set_xlabel("Grupo de riesgo (1 = el más riesgoso; 10 = el menos riesgoso)")
    ax.set_ylabel("Incumplimiento real")
    ax.set_title("Incumplimiento real por decil de riesgo")
    ax.legend(loc="upper right")
    guardar(fig, f"{prefijo}_deciles.png")

    U = g["umbrales"]["valores"]
    u = [x["umbral"] for x in U]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(u, [x["detectados_pct"] for x in U], color=AZUL, lw=2.5, label="Incumplidores detectados")
    ax.plot(u, [x["precision_pct"] for x in U], color=ORO, lw=2.5, label="Precisión (de los marcados, cuántos incumplen)")
    ax.plot(u, [x["marcados_pct"] for x in U], color=GRIS, lw=2, ls="--", label="Solicitudes marcadas para revisión")
    ax.axvline(g["umbrales"]["elegido"], color=ROJO, ls=":", lw=2)
    ax.text(g["umbrales"]["elegido"] + 0.01, 95, "umbral del cotizador: 0,25", color=ROJO, fontsize=10)
    ax.set_xlabel("Umbral de probabilidad")
    ax.set_ylabel("Porcentaje")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(FuncFormatter(porcentaje))
    ax.set_title("Qué pasa con cada umbral de revisión")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    guardar(fig, f"{prefijo}_umbrales.png")

    tm = g["matriz_umbral_0_25"]
    matriz = np.array([[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(matriz, cmap="Blues", vmin=0, vmax=matriz.max() * 1.1)
    etiquetas = [["acierto", "falsa alarma"], ["no detectado", "detectado"]]
    for i in range(2):
        for j in range(2):
            color = "white" if matriz[i, j] > matriz.max() * 0.55 else AZUL
            ax.text(j, i, f"{matriz[i, j]:,}\n{etiquetas[i][j]}", ha="center", va="center", color=color, fontsize=13)
    ax.set_xticks([0, 1], ["Predijo: pagará", "Predijo: incumplirá"])
    ax.set_yticks([0, 1], ["Real: pagó", "Real: incumplió"])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Matriz de confusión con umbral 0,25 (prueba)")
    guardar(fig, f"{prefijo}_matriz.png")


def logistica_coeficientes(m):
    C = sorted(m["coeficientes_estandarizados"].items(), key=lambda par: par[1])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh([NOMBRES.get(v, v) for v, _ in C], [c for _, c in C],
            color=[ROJO if c > 0 else VERDE for _, c in C], height=0.6)
    ax.axvline(0, color="#5f6b7a", lw=1)
    ax.set_xlabel("Coeficiente estandarizado (positivo sube el riesgo; negativo lo baja)")
    ax.set_title("Qué factores suben o bajan el riesgo")
    guardar(fig, "logistica_coeficientes.png")


def arbol_estructura(m):
    modelo = joblib.load(SALIDA / "modelos" / "arbol_decision_incumplio.joblib")
    arbol = modelo.named_steps["modelo"]
    nombres = [ETIQUETAS_VARIABLES[v] for v in m["variables"]]
    hojas = arbol.get_n_leaves()
    fig, ax = plt.subplots(figsize=(max(18, hojas * 2.7), 10))
    plot_tree(arbol, feature_names=nombres, class_names=["paga", "incumple"], filled=True,
              rounded=True, impurity=False, fontsize=9, ax=ax)
    ax.set_title(f"Árbol de decisión: {hojas} hojas. Cada nodo es una pregunta; el color indica la clase mayoritaria",
                 fontsize=14)
    guardar(fig, "arbol_estructura.png")


def arbol_profundidad(m):
    E = m["experimento_profundidad"]
    prof = [c["profundidad"] for c in E["curva"]]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(prof, [c["AUC_entrenamiento"] for c in E["curva"]], "o-", color=GRIS, label="Entrenamiento")
    ax.plot(prof, [c["AUC_validacion"] for c in E["curva"]], "o-", color=AZUL, lw=2.5, label="Validación")
    ax.axvline(E["elegida"], color=ORO, ls="--", lw=2, label=f"Profundidad elegida: {E['elegida']}")
    ax.set_xlabel("Profundidad máxima del árbol (max_depth)")
    ax.set_ylabel("AUC")
    ax.set_xticks(prof)
    ax.set_title("Más profundidad memoriza: la nota de entrenamiento sube y la de validación se cae")
    ax.legend(loc="lower right")
    guardar(fig, "arbol_profundidad.png")


def arbol_importancia(m):
    I = sorted(((k, v) for k, v in m["importancia_variables"].items() if v > 0), key=lambda par: par[1])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh([NOMBRES.get(k, k) for k, _ in I], [v * 100 for _, v in I], color=AZUL, height=0.6)
    ax.set_xlabel("Importancia (%)")
    ax.set_title("Qué variables usa el árbol")
    guardar(fig, "arbol_importancia.png")


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    print("Generando graficos en", DESTINO)
    ridge(leer("ridge_precio_m2"))
    ridge_error(leer("ridge_precio_m2"))
    boosting = leer("boosting_precio")
    boosting_dispersion(boosting)
    boosting_errores(boosting)
    boosting_importancia(boosting)
    logistica = leer("logistica_incumplio")
    clasificacion(logistica, "logistica")
    logistica_coeficientes(logistica)
    arbol = leer("arbol_decision_incumplio")
    clasificacion(arbol, "arbol")
    arbol_estructura(arbol)
    arbol_importancia(arbol)
    arbol_profundidad(arbol)


if __name__ == "__main__":
    main()
