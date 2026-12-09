package org.alacran.neuroscan.cv

import kotlin.math.abs
import kotlin.math.sqrt

/** Utilidades numéricas que replican exactamente el comportamiento de NumPy usado en Python. */
object Numerico {
    /** Redondeo "mitad al par", igual que `round()` de Python (Math.round no lo es). */
    fun redondearPar(x: Double): Int = Math.rint(x).toInt()

    /** Mediana como `numpy.median` (promedio de los dos centrales si n es par). */
    fun mediana(v: DoubleArray): Double {
        require(v.isNotEmpty())
        val s = v.sortedArray()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else 0.5 * (s[n / 2 - 1] + s[n / 2])
    }

    fun finitos(v: DoubleArray): DoubleArray = v.filter { it.isFinite() }.toDoubleArray()

    /** `numpy.gradient` con espaciado 1: diferencia central adentro y de un lado en los bordes. */
    fun gradiente(f: DoubleArray): DoubleArray {
        val n = f.size
        val g = DoubleArray(n)
        if (n < 2) return g
        g[0] = f[1] - f[0]
        g[n - 1] = f[n - 1] - f[n - 2]
        for (i in 1 until n - 1) g[i] = (f[i + 1] - f[i - 1]) / 2.0
        return g
    }

    fun media(v: DoubleArray): Double = v.sum() / v.size

    /** Desviación estándar con ddof dado. */
    fun desviacion(v: DoubleArray, ddof: Int = 0): Double {
        val m = media(v)
        var s = 0.0
        for (x in v) s += (x - m) * (x - m)
        return sqrt(s / (v.size - ddof))
    }

    /** Resuelve A·x = b por eliminación gaussiana con pivoteo parcial (A cuadrada pequeña). */
    fun resolver(a: Array<DoubleArray>, b: DoubleArray): DoubleArray {
        val n = b.size
        val m = Array(n) { i -> a[i].copyOf() }
        val y = b.copyOf()
        for (c in 0 until n) {
            var p = c
            for (r in c + 1 until n) if (abs(m[r][c]) > abs(m[p][c])) p = r
            val tmp = m[c]; m[c] = m[p]; m[p] = tmp
            val ty = y[c]; y[c] = y[p]; y[p] = ty
            for (r in c + 1 until n) {
                val f = m[r][c] / m[c][c]
                for (k in c until n) m[r][k] -= f * m[c][k]
                y[r] -= f * y[c]
            }
        }
        val x = DoubleArray(n)
        for (r in n - 1 downTo 0) {
            var s = y[r]
            for (k in r + 1 until n) s -= m[r][k] * x[k]
            x[r] = s / m[r][r]
        }
        return x
    }

    /** Tramos contiguos [inicio, fin) donde la máscara es verdadera. */
    fun segmentos(mascara: BooleanArray): List<IntArray> {
        val out = ArrayList<IntArray>()
        var i = 0
        while (i < mascara.size) {
            if (mascara[i]) {
                val a = i
                while (i < mascara.size && mascara[i]) i++
                out.add(intArrayOf(a, i))
            } else i++
        }
        return out
    }
}
