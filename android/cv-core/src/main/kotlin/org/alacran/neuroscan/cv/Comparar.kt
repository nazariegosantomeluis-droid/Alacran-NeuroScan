package org.alacran.neuroscan.cv

import kotlin.math.abs

enum class Veredicto { NO_COMPARABLE, SIN_CAMBIO_DETECTABLE, AUMENTO, DISMINUYO }

data class Comparacion(val metrica: String, val veredicto: Veredicto, val diferencia: Double?, val cmd: Double)

/** Puerto de `neuroscan_cv.stats.compare.comparar` para una métrica (B - A). */
object Comparar {
    fun comparar(
        metrica: String, validaA: Boolean, validaB: Boolean, valorA: Double?, valorB: Double?, cmd: Double,
    ): Comparacion {
        if (!(validaA && validaB) || valorA == null || valorB == null || !valorA.isFinite() || !valorB.isFinite()) {
            return Comparacion(metrica, Veredicto.NO_COMPARABLE, null, cmd)
        }
        val d = valorB - valorA
        val v = when {
            abs(d) < cmd -> Veredicto.SIN_CAMBIO_DETECTABLE
            d > 0 -> Veredicto.AUMENTO
            else -> Veredicto.DISMINUYO
        }
        return Comparacion(metrica, v, d, cmd)
    }
}
