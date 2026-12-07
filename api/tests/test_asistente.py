"""Pruebas del asistente sin internet ni clave: usan los modelos entrenados y un modelo de IA falso."""
import json
import unittest
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import asistente, servicio

DATOS_COMPLETOS = {
    "distrito": "San Isidro", "m2": 90, "habitaciones": 3, "banos": 2, "antiguedad_inmueble": 5,
    "piso": 6, "cochera": "Si", "ingreso_mensual": 7000, "deudas_mensuales": 900,
    "antiguedad_laboral": 3, "atrasos_2_anios": 0, "plazo_anios": 20, "precio_compra": 380000,
}


class ModeloFalso(BaseChatModel):
    """Imita al modelo de IA: devuelve, en orden, las respuestas que le demos."""

    respuestas: list[Any]
    turno: int = 0

    @property
    def _llm_type(self) -> str:
        return "falso"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        mensaje = self.respuestas[min(self.turno, len(self.respuestas) - 1)]
        self.turno += 1
        return ChatResult(generations=[ChatGeneration(message=mensaje)])

    def bind_tools(self, tools, **kwargs):
        return self


class PruebasNormalizacion(unittest.TestCase):
    def test_distrito_y_cochera_se_normalizan(self):
        limpio = asistente.normalizar({"distrito": "Jesús María", "cochera": "sí"})
        self.assertEqual(limpio["distrito"], "Jesus Maria")
        self.assertEqual(limpio["cochera"], "Si")


class PruebasHerramienta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        servicio.cargar()

    def test_datos_completos_dan_cotizacion(self):
        salida = asistente._cotizar(DATOS_COMPLETOS)
        self.assertEqual(salida["faltan"], [])
        cot = salida["cotizacion"]
        self.assertAlmostEqual(cot["cuota_mensual"], 2934, delta=2)      # cuota de 304.000 a 20 anios al 10 %
        self.assertIn(cot["recomendacion"], {"Aprobar", "Revisar", "Rechazar"})
        self.assertTrue(0 <= cot["prob_incumplir"] <= 1)

    def test_indica_los_datos_que_faltan(self):
        datos = dict(DATOS_COMPLETOS)
        del datos["atrasos_2_anios"]
        salida = asistente._cotizar(datos)
        self.assertIn("atrasos_2_anios", salida["faltan"])
        self.assertIsNone(salida["cotizacion"])

    def test_rechaza_valores_fuera_de_rango(self):
        salida = asistente._cotizar(dict(DATOS_COMPLETOS, m2=900))
        self.assertTrue(any(e.startswith("m2") for e in salida["errores"]))
        self.assertIsNone(salida["cotizacion"])


class PruebasAgente(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        servicio.cargar()

    def test_agente_llama_a_la_herramienta_y_devuelve_la_cotizacion(self):
        llamada = AIMessage(content="", tool_calls=[{
            "name": "cotizar_inmueble", "args": DATOS_COMPLETOS, "id": "llamada-1"}])
        final = AIMessage(content="La cotizacion sale en Revisar.")
        agente = asistente.crear_agente(modelo=ModeloFalso(respuestas=[llamada, final]))

        resultado = agente.invoke(
            {"messages": [{"role": "user", "content": "Cliente de San Isidro, 90 m2..."}]},
            {"configurable": {"thread_id": "prueba-1"}},
        )
        analisis = asistente.extraer_resultado(resultado["messages"])
        self.assertIsNotNone(analisis["cotizacion"])
        self.assertEqual(asistente.texto_de(resultado["messages"][-1]), "La cotizacion sale en Revisar.")

    def test_no_reutiliza_cotizaciones_de_turnos_anteriores(self):
        llamada = AIMessage(content="", tool_calls=[{
            "name": "cotizar_inmueble", "args": DATOS_COMPLETOS, "id": "llamada-1"}])
        agente = asistente.crear_agente(modelo=ModeloFalso(respuestas=[
            llamada, AIMessage(content="Listo."), AIMessage(content="Quieres otra cotizacion?")]))
        config = {"configurable": {"thread_id": "prueba-2"}}

        agente.invoke({"messages": [{"role": "user", "content": "Cotiza este cliente"}]}, config)
        segundo = agente.invoke({"messages": [{"role": "user", "content": "Gracias"}]}, config)
        self.assertIsNone(asistente.extraer_resultado(segundo["messages"]))


if __name__ == "__main__":
    unittest.main()
