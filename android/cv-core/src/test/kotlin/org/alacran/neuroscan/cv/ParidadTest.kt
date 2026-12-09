package org.alacran.neuroscan.cv

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.fail

/**
 * Paridad con Python: los mismos datos (SINTÉTICOS, exportados por
 * cv/scripts/exportar_paridad_kotlin.py) deben dar los mismos números en Kotlin.
 */
class ParidadTest {
    private fun recurso(nombre: String): String =
        javaClass.getResource("/$nombre")?.readText() ?: fail("Falta el recurso $nombre")

    private fun arreglo(a: JsonArray): DoubleArray =
        DoubleArray(a.size) { i -> if (a[i] is JsonNull) Double.NaN else a[i].jsonPrimitive.double }

    private fun cerca(esperado: Double, obtenido: Double, tol: Double = 1e-7, que: String = "") {
        if (esperado.isNaN()) { assertTrue(obtenido.isNaN(), "$que: se esperaba NaN y salió $obtenido"); return }
        assertTrue(abs(esperado - obtenido) <= tol * maxOf(1.0, abs(esperado)), "$que: $obtenido != $esperado")
    }

    @Test
    fun savitzkyGolayIgualAScipy() {
        val o = Json.parseToJsonElement(recurso("paridad/savgol.json")).jsonObject
        val x = arreglo(o["x"]!!.jsonArray)
        for (c in o["casos"]!!.jsonArray) {
            val caso = c.jsonObject
            val fs = caso["fs"]!!.jsonPrimitive.double
            val v = caso["ventana_s"]!!.jsonPrimitive.double
            val d = caso["deriv"]!!.jsonPrimitive.int
            val esp = arreglo(caso["esperado"]!!.jsonArray)
            val obt = SavitzkyGolay.filtrar(x, fs, v, 2, d)
            for (i in esp.indices) cerca(esp[i], obt[i], 1e-9, "fs=$fs v=$v d=$d i=$i")
        }
    }

    private fun casoOcular(nombre: String) {
        val o = Json.parseToJsonElement(recurso("paridad/$nombre.json")).jsonObject
        val fs = o["fs"]!!.jsonPrimitive.double
        val cfgJ = o["config"]!!.jsonObject
        val cfg = ConfigSacadas(
            lam = cfgJ["lam"]!!.jsonPrimitive.double,
            velMin = cfgJ["vel_min"]!!.jsonPrimitive.double,
            durMinS = cfgJ["dur_min_s"]!!.jsonPrimitive.double,
            sepMinS = cfgJ["sep_min_s"]!!.jsonPrimitive.double,
            ampMin = cfgJ["amp_min"]!!.jsonPrimitive.double,
            ventanaS = cfgJ["ventana_s"]!!.jsonPrimitive.double,
        )
        val t = arreglo(o["t"]!!.jsonArray)
        val x = arreglo(o["x"]!!.jsonArray)
        val y = arreglo(o["y"]!!.jsonArray)
        val ex = arreglo(o["estimulo_x"]!!.jsonArray)
        val ey = arreglo(o["estimulo_y"]!!.jsonArray)
        val esp = o["esperado"]!!.jsonObject

        val sac = Sacadas.detectar(t, x, y, fs, cfg)
        val espSac = esp["sacadas"]!!.jsonArray
        assertEquals(espSac.size, sac.size, "$nombre: número de sacadas")
        for ((i, e) in espSac.withIndex()) {
            val f = e.jsonArray
            assertEquals(f[0].jsonPrimitive.int, sac[i].inicio, "$nombre sacada $i inicio")
            assertEquals(f[1].jsonPrimitive.int, sac[i].fin, "$nombre sacada $i fin")
            cerca(f[2].jsonPrimitive.double, sac[i].dx, 1e-7, "$nombre dx $i")
            cerca(f[3].jsonPrimitive.double, sac[i].dy, 1e-7, "$nombre dy $i")
            cerca(f[4].jsonPrimitive.double, sac[i].velPico, 1e-7, "$nombre vel $i")
        }
        val intr = Sacadas.clasificarIntrusiones(sac, x, y, ex, ey, fs)
        assertEquals(esp["intrusion"]!!.jsonArray.map { it.jsonPrimitive.boolean }, intr, "$nombre intrusiones")
        val ang = sac.filterIndexed { i, _ -> intr[i] }.map { it.direccion }.toDoubleArray()
        cerca(esp["dispersion_axial"]!!.jsonPrimitive.double, Metricas.dispersionDireccional(ang, true), 1e-9, "axial")
        cerca(esp["dispersion_vectorial"]!!.jsonPrimitive.double, Metricas.dispersionDireccional(ang, false), 1e-9, "vect")
        val fij = o["fijacion_sin_sacadas"]!!.jsonArray.map { it.jsonPrimitive.boolean }
        val fx = x.filterIndexed { i, _ -> fij[i] }.toDoubleArray()
        val fy = y.filterIndexed { i, _ -> fij[i] }.toDoubleArray()
        cerca(esp["bcea_fijacion"]!!.jsonPrimitive.double, Metricas.bcea(fx, fy), 1e-9, "bcea")
    }

    @Test fun fijacion30() = casoOcular("g02_fijacion_30")
    @Test fun swjConCabeza60() = casoOcular("g04_swj_cabeza_60")
    @Test fun opsoclono60() = casoOcular("g05_opsoclono_60")
    @Test fun opsoclono30() = casoOcular("g06_opsoclono_30")
    @Test fun nistagmo60() = casoOcular("g07_nistagmo_60")

    @Test
    fun modeloDeCalidadIgualAPython() {
        val m = ModeloCalidad.desdeJson(recurso("calidad_SINTETICO.json"))
        assertEquals("sintetico", m.datos)
        val o = Json.parseToJsonElement(recurso("paridad/calidad.json")).jsonObject
        val xs = o["X"]!!.jsonArray
        val ps = arreglo(o["p"]!!.jsonArray)
        for (i in 0 until xs.size) cerca(ps[i], m.probabilidadValida(arreglo(xs[i].jsonArray)), 1e-12, "p $i")
    }
}
