package org.alacran.neuroscan.cv

import kotlin.math.PI
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class BasicoTest {
    @Test
    fun redondeoComoPython() {
        assertEquals(2, Numerico.redondearPar(2.5))
        assertEquals(4, Numerico.redondearPar(3.5))
        assertEquals(3, SavitzkyGolay.ventanaImpar(30.0, 0.05, 2))
        assertEquals(7, SavitzkyGolay.ventanaImpar(60.0, 0.1, 2))
    }

    @Test
    fun dispersion() {
        val ocho = DoubleArray(8) { it * PI / 4 }
        assertEquals(1.0, Metricas.dispersionDireccional(ocho), 1e-12)
        val idaVuelta = doubleArrayOf(0.0, PI, 0.0, PI)
        assertEquals(0.0, Metricas.dispersionDireccional(idaVuelta, axial = true), 1e-12)
        assertEquals(1.0, Metricas.dispersionDireccional(idaVuelta, axial = false), 1e-12)
        assertTrue(Metricas.dispersionDireccional(doubleArrayOf(0.1)).isNaN())
    }

    @Test
    fun comparar() {
        assertEquals(Veredicto.SIN_CAMBIO_DETECTABLE, Comparar.comparar("m", true, true, 1.0, 1.1, 0.2).veredicto)
        assertEquals(Veredicto.AUMENTO, Comparar.comparar("m", true, true, 1.0, 1.5, 0.2).veredicto)
        assertEquals(Veredicto.DISMINUYO, Comparar.comparar("m", true, true, 1.0, 0.5, 0.2).veredicto)
        assertEquals(Veredicto.NO_COMPARABLE, Comparar.comparar("m", false, true, 1.0, 0.5, 0.2).veredicto)
    }

    @Test
    fun derivadaDeRecta() {
        val x = DoubleArray(50) { 3.0 * it / 60.0 }
        val d = SavitzkyGolay.filtrar(x, 60.0, 0.1, 2, 1)
        d.forEach { assertEquals(3.0, it, 1e-9) }
    }
}
