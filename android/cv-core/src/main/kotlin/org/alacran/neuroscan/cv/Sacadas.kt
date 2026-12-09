package org.alacran.neuroscan.cv

import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Una sacada; índices sobre la señal remuestreada a frecuencia fija. */
data class Sacada(
    val inicio: Int,
    val fin: Int,
    val tInicio: Double,
    val tFin: Double,
    val dx: Double,
    val dy: Double,
    val velPico: Double,
) {
    val amplitud: Double get() = hypot(dx, dy)
    val direccion: Double get() = atan2(dy, dx)
}

/** Parámetros de detección; los valores por defecto son los de `pipeline.Config` en Python. */
data class ConfigSacadas(
    val lam: Double = 6.0,
    val velMin: Double = 0.0,
    val durMinS: Double = 0.012,
    val sepMinS: Double = 0.012,
    val ampMin: Double = 0.0,
    val ventanaS: Double = 0.05,
)

/**
 * Detección de sacadas por umbral de velocidad adaptativo (Engbert y Kliegl 2003), puerto
 * línea por línea de `neuroscan_cv.ocular.saccades.detectar_sacadas`.
 */
object Sacadas {
    fun sigmaMediana(v: DoubleArray): Double {
        val f = Numerico.finitos(v)
        if (f.isEmpty()) return Double.NaN
        var s2 = Numerico.mediana(DoubleArray(f.size) { f[it] * f[it] }) - Numerico.mediana(f).let { it * it }
        if (s2 <= Math.ulp(1.0)) {
            val m = Numerico.media(f)
            s2 = Numerico.media(DoubleArray(f.size) { f[it] * f[it] }) - m * m
        }
        return sqrt(max(s2, 0.0))
    }

    fun detectar(t: DoubleArray, x: DoubleArray, y: DoubleArray, fs: Double, cfg: ConfigSacadas = ConfigSacadas()): List<Sacada> {
        val vx = SavitzkyGolay.filtrar(x, fs, cfg.ventanaS, 2, 1)
        val vy = SavitzkyGolay.filtrar(y, fs, cfg.ventanaS, 2, 1)
        val sx = sigmaMediana(vx)
        val sy = sigmaMediana(vy)
        if (!sx.isFinite() || !sy.isFinite()) return emptyList()
        val ex = max(cfg.lam * sx, 1e-9)
        val ey = max(cfg.lam * sy, 1e-9)
        val n = x.size
        val sobre = BooleanArray(n) { i ->
            val okv = vx[i].isFinite() && vy[i].isFinite()
            okv && (vx[i] / ex).let { it * it } + (vy[i] / ey).let { it * it } > 1.0 &&
                (cfg.velMin <= 0 || hypot(vx[i], vy[i]) >= cfg.velMin)
        }
        val corridas = Numerico.segmentos(sobre)
        val sepMin = max(ceil(cfg.sepMinS * fs).toInt() - 1, 0)
        val unidas = ArrayList<IntArray>()
        for (r in corridas) {
            val u = unidas.lastOrNull()
            if (u != null && r[0] - u[1] <= sepMin && mismoSentido(vx, vy, u, r)) u[1] = r[1]
            else unidas.add(intArrayOf(r[0], r[1]))
        }
        val durMin = max(ceil(cfg.durMinS * fs - 1e-9).toInt(), 1)
        val xs = SavitzkyGolay.filtrar(x, fs, cfg.ventanaS, 2, 0)
        val ys = SavitzkyGolay.filtrar(y, fs, cfg.ventanaS, 2, 0)
        val out = ArrayList<Sacada>()
        for (u in unidas) {
            val (a, b) = u[0] to u[1]
            if (b - a < durMin) continue
            val i0 = max(a - 1, 0)
            val i1 = min(b, n - 1)
            if (!(xs[i0].isFinite() && xs[i1].isFinite() && ys[i0].isFinite() && ys[i1].isFinite())) continue
            val dx = xs[i1] - xs[i0]
            val dy = ys[i1] - ys[i0]
            if (hypot(dx, dy) < cfg.ampMin) continue
            var pico = Double.NEGATIVE_INFINITY
            for (i in a until b) pico = max(pico, hypot(vx[i], vy[i]))
            out.add(Sacada(a, b - 1, t[a], t[b - 1], dx, dy, pico))
        }
        return out
    }

    private fun mismoSentido(vx: DoubleArray, vy: DoubleArray, r1: IntArray, r2: IntArray): Boolean {
        fun suma(v: DoubleArray, r: IntArray) = (r[0] until r[1]).sumOf { if (v[it].isFinite()) v[it] else 0.0 }
        return suma(vx, r1) * suma(vx, r2) + suma(vy, r1) * suma(vy, r2) > 0
    }

    /** Puerto de `clasificar_intrusiones`: toda sacada no pedida por el estímulo es intrusión. */
    fun clasificarIntrusiones(
        sacadas: List<Sacada>, x: DoubleArray, y: DoubleArray,
        objetivoX: DoubleArray?, objetivoY: DoubleArray?, fs: Double,
        reduccionMin: Double = 0.5, velEstatico: Double = 0.5,
    ): List<Boolean> {
        if (objetivoX == null || objetivoY == null) return List(sacadas.size) { true }
        val n = x.size
        val gx = Numerico.gradiente(objetivoX)
        val gy = Numerico.gradiente(objetivoY)
        val vobj = DoubleArray(n) { hypot(gx[it], gy[it]) * fs }
        val previo = max(Numerico.redondearPar(0.5 * fs), 1)
        return sacadas.map { s ->
            val i0 = max(s.inicio - 1, 0)
            val i1 = min(s.fin + 1, n - 1)
            var quieto = true
            for (i in max(i0 - previo, 0)..i1) if (!(vobj[i].isFinite() && vobj[i] < velEstatico)) { quieto = false; break }
            if (quieto) return@map true
            val e0 = hypot(x[i0] - objetivoX[i0], y[i0] - objetivoY[i0])
            val e1 = hypot(x[i1] - objetivoX[i1], y[i1] - objetivoY[i1])
            if (!(e0.isFinite() && e1.isFinite())) return@map false
            !(e0 - e1 >= reduccionMin * s.amplitud)
        }
    }

}
