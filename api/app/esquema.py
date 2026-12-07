"""Reglas de los datos de entrada. La API y el asistente usan las mismas."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

DISTRITOS = Literal["Miraflores", "San Isidro", "Barranco", "Surco",
                    "La Molina", "Jesus Maria", "San Miguel", "Callao"]


class Inmueble(BaseModel):
    distrito: DISTRITOS
    m2: float = Field(ge=30, le=300)
    habitaciones: int = Field(ge=1, le=6)
    banos: int = Field(ge=1, le=5)
    antiguedad_inmueble: int = Field(ge=0, le=60)
    piso: int = Field(ge=1, le=30)
    cochera: Literal["Si", "No"]


class Cotizacion(Inmueble):
    ingreso_mensual: float = Field(ge=500, le=200000)
    deudas_mensuales: float = Field(ge=0, le=100000)
    antiguedad_laboral: int = Field(ge=0, le=50)
    atrasos_2_anios: int = Field(ge=0, le=10)
    plazo_anios: int = Field(ge=5, le=30)
    precio_compra: Optional[float] = Field(default=None, ge=50000, le=5000000)


class PreguntaAsistente(BaseModel):
    mensaje: str = Field(min_length=1, max_length=1000)
    sesion_id: Optional[str] = None


class RespuestaAsistente(BaseModel):
    respuesta: str
    sesion_id: str
    cotizacion: Optional[dict] = None
    faltan: list[str] = []
    campos: Optional[dict] = None
