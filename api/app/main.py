"""API de Inmobiliaria Certus (ficticia): catalogo, fichas de modelos, cotizador y asistente.

Sirve tambien el sitio (carpeta web/) en la misma direccion.
Uso local:  uvicorn app.main:app --port 8020   (desde la carpeta api/)
La clave de Google va en api/.env (GOOGLE_API_KEY=...). Ese archivo no se sube a GitHub.
"""
import json
import os
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app import asistente, servicio  # noqa: E402
from app.esquema import Cotizacion, PreguntaAsistente, RespuestaAsistente  # noqa: E402

WEB = Path(__file__).resolve().parent.parent.parent / "web"
MAX_MENSAJES_DIA = int(os.getenv("MAX_MENSAJES_DIA", "200"))
MAX_MENSAJES_SESION = int(os.getenv("MAX_MENSAJES_SESION", "30"))

estado = {"agente": None, "dia": date.today(), "total_hoy": 0, "por_sesion": defaultdict(int)}


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    servicio.cargar()
    try:
        estado["agente"] = asistente.crear_agente()
    except Exception as error:  # sin clave o sin internet: el resto de la API sigue funcionando
        print(f"AVISO: el asistente no esta listo ({error}). Revisa GOOGLE_API_KEY en api/.env")
    yield


app = FastAPI(title="Inmobiliaria Certus (ficticia)", version="1.0", lifespan=ciclo_de_vida)


@app.get("/api/salud")
def salud():
    return {"estado": "ok", "modelos_cargados": len(servicio.MODELOS),
            "asistente_listo": estado["agente"] is not None}


@app.get("/api/modelos")
def modelos():
    return servicio.modelos_resumen()


@app.get("/api/modelos/{id_modelo}")
def modelo(id_modelo: str):
    detalle = servicio.modelo_detalle(id_modelo)
    if detalle is None:
        raise HTTPException(status_code=404, detail="Modelo no encontrado")
    return detalle


@app.get("/api/validacion")
def validacion():
    ruta = servicio.CARPETA_MODELOS / "validacion.json"
    if not ruta.exists():
        raise HTTPException(status_code=404, detail="Aun no hay reporte de validacion")
    return json.loads(ruta.read_text(encoding="utf-8"))


@app.get("/api/catalogo")
def catalogo():
    return servicio.catalogo()


@app.post("/api/cotizar")
def cotizar(datos: Cotizacion):
    return servicio.cotizar(datos.model_dump())


@app.post("/api/asistente", response_model=RespuestaAsistente)
def chat_asistente(pregunta: PreguntaAsistente):
    if estado["agente"] is None:
        raise HTTPException(status_code=503, detail="El asistente no esta listo: falta la clave del modelo de IA en el servidor.")

    hoy = date.today()
    if hoy != estado["dia"]:
        estado.update(dia=hoy, total_hoy=0)
        estado["por_sesion"].clear()
    if estado["total_hoy"] >= MAX_MENSAJES_DIA:
        raise HTTPException(status_code=429, detail="Se alcanzo el limite diario de mensajes del asistente. Intenta manana.")

    sesion = pregunta.sesion_id or str(uuid.uuid4())
    if estado["por_sesion"][sesion] >= MAX_MENSAJES_SESION:
        raise HTTPException(status_code=429, detail="Esta conversacion llego a su limite. Empieza una nueva.")

    estado["total_hoy"] += 1
    estado["por_sesion"][sesion] += 1
    try:
        resultado = estado["agente"].invoke(
            {"messages": [{"role": "user", "content": pregunta.mensaje}]},
            {"configurable": {"thread_id": sesion}},
        )
    except Exception as error:
        raise HTTPException(status_code=502, detail=f"El modelo de IA no respondio: {error}")

    mensajes = resultado["messages"]
    analisis = asistente.extraer_resultado(mensajes)
    respuesta = asistente.texto_de(mensajes[-1])
    return RespuestaAsistente(
        respuesta=respuesta,
        sesion_id=sesion,
        cotizacion=analisis["cotizacion"] if analisis else None,
        faltan=analisis["faltan"] if analisis else [],
        campos=analisis["datos"] if analisis else None,
    )


# El sitio se sirve al final, para que no tape las rutas de la API.
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
