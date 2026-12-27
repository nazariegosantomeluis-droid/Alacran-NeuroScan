package org.alacran.neuroscan.cv

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.util.zip.GZIPInputStream
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail

/**
 * Casos completos SINTÉTICOS (tablas de puntos -> Resultado) exportados por
 * cv/scripts/exportar_casos_kotlin.py.
 *
 * Hoy comprueba que Kotlin los puede leer y la probabilidad del modelo de calidad, que ya está
 * portada. FALTA (Fase 3): procesar `entrada` y comparar todo contra `esperado`.
 */
class CasosTest {
    private fun flujo(nombre: String) =
        javaClass.getResourceAsStream("/$nombre") ?: fail("Falta el recurso $nombre")

    private fun texto(nombre: String) = flujo(nombre).use { it.readBytes().toString(Charsets.UTF_8) }

    private fun caso(nombre: String): JsonObject =
        GZIPInputStream(flujo("casos/$nombre.json.gz")).use {
            Json.parseToJsonElement(it.readBytes().toString(Charsets.UTF_8)).jsonObject
        }

    private val nombres = Json.parseToJsonElement(texto("casos/indice.json")).jsonArray
        .map { it.jsonPrimitive.content }

    @Test
    fun losCasosSeLeenCompletos() {
        assertTrue(nombres.isNotEmpty())
        for (nombre in nombres) {
            val c = caso(nombre)
            assertEquals(1, c["formato"]!!.jsonPrimitive.int, nombre)
            assertTrue(c["sintetico"]!!.jsonPrimitive.boolean, nombre)
            val cara = c["entrada"]!!.jsonObject["cara"]!!.jsonObject
            val n = cara["t_s"]!!.jsonArray.size
            for (punto in cara["puntos"]!!.jsonArray[0].jsonObject.values)
                for (eje in listOf("x", "y")) assertEquals(n, punto.jsonObject[eje]!!.jsonArray.size, nombre)
            val e = c["esperado"]!!.jsonObject
            if (!e["calidad"]!!.jsonObject["valida"]!!.jsonPrimitive.boolean)
                assertEquals(0, e["metricas"]!!.jsonArray.size, "$nombre: no válida y con métricas")
        }
    }

    @Test
    fun probabilidadDeCalidadIgualAPython() {
        val textoModelo = texto("calidad_SINTETICO.json")
        val modelo = ModeloCalidad.desdeJson(textoModelo)
        val orden = Json.parseToJsonElement(textoModelo).jsonObject["variables"]!!.jsonArray
            .map { it.jsonPrimitive.content }
        var revisados = 0
        for (nombre in nombres) {
            val q = caso(nombre)["esperado"]!!.jsonObject["calidad"]!!.jsonObject
            val p = q["probabilidad_valida"]!!
            if (p is JsonNull) continue
            val x = DoubleArray(orden.size) { i ->
                val v = q["caracteristicas"]!!.jsonObject[orden[i]]
                if (v == null || v is JsonNull) Double.NaN else v.jsonPrimitive.double
            }
            assertTrue(abs(modelo.probabilidadValida(x) - p.jsonPrimitive.double) < 1e-9, nombre)
            revisados++
        }
        assertTrue(revisados >= 4, "solo $revisados casos con modelo")
    }
}
