package org.alacran.neuroscan.cv

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.exp

/**
 * Modelo de calidad exportado por `python -m neuroscan_cv.export` (regresión logística
 * estandarizada + calibración de Platt + umbral). Se lee del mismo JSON que Python.
 */
class ModeloCalidad(
    val variables: List<String>,
    private val media: DoubleArray,
    private val escala: DoubleArray,
    private val coef: DoubleArray,
    private val intercepto: Double,
    private val plattA: Double,
    private val plattB: Double,
    val umbral: Double,
    val datos: String,
    private val limiteInf: DoubleArray? = null,
    private val limiteSup: DoubleArray? = null,
) {
    fun probabilidadValida(x: DoubleArray): Double {
        require(x.size == variables.size) { "Se esperaban ${variables.size} variables" }
        var d = intercepto
        for (i in x.indices) {
            var v = if (x[i].isFinite()) x[i] else media[i]
            // topes: pasar de "suficiente" no compensa otro defecto
            if (limiteInf != null) v = maxOf(v, limiteInf[i])
            if (limiteSup != null) v = minOf(v, limiteSup[i])
            d += coef[i] * (v - media[i]) / escala[i]
        }
        return 1.0 / (1.0 + exp(-(plattA * d + plattB)))
    }

    fun esValida(x: DoubleArray): Boolean = probabilidadValida(x) >= umbral

    companion object {
        fun desdeJson(texto: String): ModeloCalidad {
            val o = Json.parseToJsonElement(texto) as JsonObject
            fun arr(k: String) = o[k]!!.jsonArray.map { it.jsonPrimitive.double }.toDoubleArray()
            fun num(k: String) = o[k]!!.jsonPrimitive.double
            // null completo = modelo sin topes; null en una posición = esa variable no tiene tope
            fun limites(k: String, sinTope: Double) = (o[k] as? JsonArray)
                ?.map { it.jsonPrimitive.doubleOrNull ?: sinTope }?.toDoubleArray()
            return ModeloCalidad(
                variables = o["variables"]!!.jsonArray.map { it.jsonPrimitive.content },
                media = arr("media"), escala = arr("escala"), coef = arr("coef"),
                intercepto = num("intercepto"), plattA = num("platt_a"), plattB = num("platt_b"),
                umbral = num("umbral"), datos = o["datos"]?.jsonPrimitive?.content ?: "desconocido",
                limiteInf = limites("limite_inf", Double.NEGATIVE_INFINITY),
                limiteSup = limites("limite_sup", Double.POSITIVE_INFINITY),
            )
        }
    }
}
