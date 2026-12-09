package org.alacran.neuroscan.cv

import kotlin.math.pow

/**
 * Filtro de Savitzky-Golay (Savitzky y Golay 1964), equivalente a
 * `scipy.signal.savgol_filter(..., mode="interp")` aplicado por tramos válidos, como en
 * `neuroscan_cv.ocular.filters.savgol`. Los coeficientes se calculan aquí por mínimos
 * cuadrados, así que no hace falta leer `savgol.json` (que sirve para verificar).
 */
object SavitzkyGolay {
    fun ventanaImpar(fs: Double, ventanaS: Double, orden: Int): Int {
        var n = Numerico.redondearPar(ventanaS * fs)
        n = maxOf(n, orden + 1, 3)
        if (n % 2 == 0) n += 1
        return n
    }

    /** Coeficientes c tales que estimación = Σ c_j·y_j, evaluando en z (relativo al centro). */
    fun coeficientes(n: Int, orden: Int, deriv: Int, delta: Double, z: Double): DoubleArray {
        val h = n / 2
        val p = orden + 1
        // A[j][k] = (j - h)^k ; normal: (AᵀA) β = Aᵀ y  ->  c = e ᵀ (AᵀA)⁻¹ Aᵀ
        val ata = Array(p) { DoubleArray(p) }
        for (a in 0 until p) for (b in 0 until p) {
            var s = 0.0
            for (j in 0 until n) s += (j - h).toDouble().pow(a + b)
            ata[a][b] = s
        }
        // e_k = d^deriv/dz^deriv de z^k evaluado en z, dividido por delta^deriv
        val e = DoubleArray(p) { k ->
            if (k < deriv) 0.0
            else {
                var f = 1.0
                for (i in 0 until deriv) f *= (k - i).toDouble()
                f * z.pow(k - deriv) / delta.pow(deriv)
            }
        }
        val w = Numerico.resolver(ata, e) // (AᵀA)⁻¹ e  (AᵀA es simétrica)
        return DoubleArray(n) { j ->
            var s = 0.0
            for (k in 0 until p) s += w[k] * (j - h).toDouble().pow(k)
            s
        }
    }

    private fun aplicarTramo(y: DoubleArray, n: Int, orden: Int, deriv: Int, delta: Double): DoubleArray {
        val l = y.size
        val h = n / 2
        val out = DoubleArray(l)
        val centro = coeficientes(n, orden, deriv, delta, 0.0)
        for (i in h until l - h) {
            var s = 0.0
            for (j in 0 until n) s += centro[j] * y[i - h + j]
            out[i] = s
        }
        // bordes: polinomio ajustado a la primera / última ventana (mode="interp")
        for (i in 0 until h) {
            val c = coeficientes(n, orden, deriv, delta, (i - h).toDouble())
            var s = 0.0
            for (j in 0 until n) s += c[j] * y[j]
            out[i] = s
        }
        for (i in l - h until l) {
            val c = coeficientes(n, orden, deriv, delta, (i - (l - n) - h).toDouble())
            var s = 0.0
            for (j in 0 until n) s += c[j] * y[l - n + j]
            out[i] = s
        }
        return out
    }

    fun filtrar(x: DoubleArray, fs: Double, ventanaS: Double = 0.05, orden: Int = 2, deriv: Int = 0): DoubleArray {
        val out = DoubleArray(x.size) { Double.NaN }
        val n = ventanaImpar(fs, ventanaS, orden)
        val validos = BooleanArray(x.size) { x[it].isFinite() }
        for (seg in Numerico.segmentos(validos)) {
            val (a, b) = seg[0] to seg[1]
            if (b - a >= n) {
                val r = aplicarTramo(x.copyOfRange(a, b), n, orden, deriv, 1.0 / fs)
                r.copyInto(out, a)
            } else if (deriv == 0) {
                for (i in a until b) out[i] = x[i]
            }
        }
        return out
    }
}
