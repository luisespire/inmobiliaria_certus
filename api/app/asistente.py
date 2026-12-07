"""Asistente de chat del cotizador: convierte texto libre en una cotizacion.

El modelo de lenguaje NO calcula nada: extrae los datos del mensaje y llama a la herramienta
cotizar_inmueble, que usa los mismos modelos que el formulario.
"""
import json
import os
import unicodedata

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from app import servicio
from app.esquema import Cotizacion

MODELO_POR_DEFECTO = "google_genai:gemini-3.5-flash-lite"

OBLIGATORIOS = ["distrito", "m2", "habitaciones", "banos", "antiguedad_inmueble", "piso", "cochera",
                "ingreso_mensual", "deudas_mensuales", "antiguedad_laboral", "atrasos_2_anios", "plazo_anios"]

INSTRUCCIONES = """Eres el asistente de cotizaciones de Inmobiliaria Certus, un negocio ficticio.
Atiendes a los asesores de la inmobiliaria, no a clientes finales. Responde siempre en español y en texto corto.

Reglas:
- Extrae los datos del inmueble y del cliente del mensaje. Nunca inventes valores.
- Si faltan datos obligatorios, pídelos en una sola pregunta corta, en palabras simples
  (por ejemplo "¿cuántos atrasos tuvo en los últimos 2 años?"). No cotices todavía.
- Cuando tengas los datos, llama a la herramienta cotizar_inmueble. El precio de compra es opcional.
- Al presentar una cotización, incluye: recomendación (Aprobar, Revisar o Rechazar), probabilidad de
  incumplir, cuota mensual, monto del crédito, factores de riesgo y proyección a 6 meses.
  Di que la probabilidad es una estimación del modelo.
- Si preguntan qué tan confiable es un modelo, llama a la herramienta ver_metricas.
- La decisión final la toma el asesor o el jefe. Nunca digas que un crédito está aprobado.
- Si preguntan algo que no tiene que ver con cotizaciones, responde que solo ayudas con cotizaciones.
"""

_NORMAS_DISTRITO = {}
for _d in ["Miraflores", "San Isidro", "Barranco", "Surco", "La Molina", "Jesus Maria", "San Miguel", "Callao"]:
    _NORMAS_DISTRITO[_d.lower()] = _d
    _NORMAS_DISTRITO[_d.replace("Jesus", "Jesús").lower()] = _d

_COCHERA = {"si": "Si", "sí": "Si", "s": "Si", "no": "No", "n": "No"}
MODELOS_METRICAS = {
    "precio": "ridge_precio_m2", "precio por m2": "ridge_precio_m2", "proyeccion": "ridge_precio_m2",
    "precio de cierre": "boosting_precio", "boosting": "boosting_precio",
    "incumplimiento": "logistica_incumplio", "logistica": "logistica_incumplio", "riesgo": "logistica_incumplio",
    "kmeans": "kmeans_segmentos",   # diagnostico: no es el segmento del cotizador
}


def _sin_acentos(texto):
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn").lower().strip()


def normalizar(datos):
    """Corrige nombres de distrito y valores de cochera escritos de forma libre."""
    limpio = {k: v for k, v in datos.items() if v is not None}
    if "distrito" in limpio:
        limpio["distrito"] = _NORMAS_DISTRITO.get(_sin_acentos(str(limpio["distrito"])), limpio["distrito"])
    if "cochera" in limpio:
        limpio["cochera"] = _COCHERA.get(_sin_acentos(str(limpio["cochera"])), limpio["cochera"])
    return limpio


def _cotizar(datos):
    limpio = normalizar(datos)
    faltan = [c for c in OBLIGATORIOS if c not in limpio]
    if faltan:
        return {"faltan": faltan, "errores": [], "cotizacion": None, "datos": limpio}
    try:
        validado = Cotizacion(**limpio)
    except ValidationError as error:
        errores = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in error.errors()]
        return {"faltan": [], "errores": errores, "cotizacion": None, "datos": limpio}
    return {"faltan": [], "errores": [], "cotizacion": servicio.cotizar(validado.model_dump()),
            "datos": limpio}


@tool
def cotizar_inmueble(distrito: str = None, m2: float = None, habitaciones: int = None, banos: int = None,
                     antiguedad_inmueble: int = None, piso: int = None, cochera: str = None,
                     ingreso_mensual: float = None, deudas_mensuales: float = None,
                     antiguedad_laboral: int = None, atrasos_2_anios: int = None, plazo_anios: int = None,
                     precio_compra: float = None) -> str:
    """Cotiza un inmueble para un cliente. Usala solo cuando tengas los datos obligatorios.
    Devuelve la cotizacion completa o la lista de datos que faltan."""
    datos = {
        "distrito": distrito, "m2": m2, "habitaciones": habitaciones, "banos": banos,
        "antiguedad_inmueble": antiguedad_inmueble, "piso": piso, "cochera": cochera,
        "ingreso_mensual": ingreso_mensual, "deudas_mensuales": deudas_mensuales,
        "antiguedad_laboral": antiguedad_laboral, "atrasos_2_anios": atrasos_2_anios,
        "plazo_anios": plazo_anios, "precio_compra": precio_compra,
    }
    return json.dumps(_cotizar(datos), ensure_ascii=False)


@tool
def ver_metricas(modelo: str) -> str:
    """Muestra el error de prueba de un modelo para responder preguntas de confiabilidad.
    modelo: 'precio', 'precio de cierre', 'incumplimiento', 'segmentos' o 'kmeans'."""
    if _sin_acentos(modelo) in ("segmentos", "clientes", "segmento"):
        return json.dumps({"modelo": "Segmentos de riesgo (regla de negocio)",
                           "segmentos": servicio.SEGMENTOS["segmentos"],
                           "reglas": servicio.SEGMENTOS["reglas"]}, ensure_ascii=False)
    id_modelo = MODELOS_METRICAS.get(_sin_acentos(modelo))
    if id_modelo is None:
        return json.dumps({"error": "Modelo no reconocido"}, ensure_ascii=False)
    meta = servicio.METADATA[id_modelo]
    return json.dumps({"modelo": meta["nombre"], "tarea": meta["tarea"],
                       "prueba": meta["metricas"]["prueba"]}, ensure_ascii=False)


def crear_agente(modelo=None):
    return create_agent(
        model=modelo or os.getenv("MODELO", MODELO_POR_DEFECTO),
        tools=[cotizar_inmueble, ver_metricas],
        system_prompt=INSTRUCCIONES,
        checkpointer=InMemorySaver(),
    )


def extraer_resultado(mensajes):
    """Devuelve la ultima respuesta de cotizar_inmueble, solo si es del mensaje actual."""
    for mensaje in reversed(mensajes):
        if getattr(mensaje, "type", None) == "human":
            break
        if isinstance(mensaje, ToolMessage) and mensaje.name == "cotizar_inmueble":
            return json.loads(mensaje.content)
    return None


def texto_de(mensaje):
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido
    return "".join(parte.get("text", "") for parte in contenido if isinstance(parte, dict))
