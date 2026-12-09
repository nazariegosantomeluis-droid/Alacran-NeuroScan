package org.alacran.neuroscan.cv

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/** Puerto de `neuroscan_cv.ocular.metrics`. */
object Metricas {
    /** 1 - longitud del vector medio; axial = ángulos duplicados (ver docs/metricas.md). */
    fun dispersionDireccional(angulos: DoubleArray, axial: Boolean = true, minEventos: Int = 3): Double {
        if (angulos.size < minEventos) return Double.NaN
        var c = 0.0
        var s = 0.0
        for (a0 in angulos) {
            val a = if (axial) 2 * a0 else a0
            c += cos(a); s += sin(a)
        }
        return 1.0 - hypot(c / angulos.size, s / angulos.size)
    }

    /** BCEA = 2·k·π·σx·σy·√(1-ρ²), k = -ln(1-P). */
    fun bcea(x: DoubleArray, y: DoubleArray, proporcion: Double = 0.682): Double {
        val idx = x.indices.filter { x[it].isFinite() && y[it].isFinite() }
        if (idx.size < 3) return Double.NaN
        val xs = DoubleArray(idx.size) { x[idx[it]] }
        val ys = DoubleArray(idx.size) { y[idx[it]] }
        val sx = Numerico.desviacion(xs, 1)
        val sy = Numerico.desviacion(ys, 1)
        if (sx == 0.0 || sy == 0.0) return 0.0
        val mx = Numerico.media(xs)
        val my = Numerico.media(ys)
        var cxy = 0.0
        for (i in xs.indices) cxy += (xs[i] - mx) * (ys[i] - my)
        val rho = (cxy / (xs.size - 1)) / (sx * sy)
        val k = -ln(1 - proporcion)
        return 2 * k * PI * sx * sy * sqrt(max(1 - rho * rho, 0.0))
    }

    fun tasaPorSegundo(nEventos: Int, tiempoValidoS: Double): Double =
        if (tiempoValidoS > 0) nEventos / tiempoValidoS else Double.NaN
}
