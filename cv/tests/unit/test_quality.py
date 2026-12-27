import json
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, laplace

from neuroscan_cv.data import sintetico, sintetico_calidad, sintetico_capturas
from neuroscan_cv.quality import augment, features, model, rules


def _imagen(rng):
    yy, xx = np.mgrid[0:240, 0:320]
    base = 128 + 60 * np.sin(xx / 4.0) * np.cos(yy / 5.0)
    img = np.stack([base, base, base], -1) + rng.normal(0, 3, (240, 320, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_caracteristicas_de_imagen_responden_a_degradaciones(rng):
    img = _imagen(rng)
    b0, _, n0 = features.caracteristicas_cuadro(img, None)
    b1, _, _ = features.caracteristicas_cuadro(augment.oscurecer(img), None)
    _, _, n2 = features.caracteristicas_cuadro(augment.desenfocar(img, 3), None)
    _, _, n3 = features.caracteristicas_cuadro(augment.desenfoque_movimiento(img, 15), None)
    assert b1 < 0.4 * b0
    # La imagen es una onda suave, sin bordes: a 64 px el desenfoque la baja a ~40 %. La separación
    # estricta se prueba con ojos en test_nitidez_depende_poco_de_la_distancia_y_separa_lo_borroso.
    assert n2 < 0.5 * n0 and n3 < 0.5 * n0


def test_aumentos_conservan_forma(rng):
    img = _imagen(rng)
    for nombre in augment.AUMENTOS:
        out, motivo = augment.aplicar(nombre, img)
        assert out.shape == img.shape and out.dtype == np.uint8 and motivo
    t = augment.perder_cuadros(np.arange(100) / 30, 0.1)
    assert len(t) == 90 and t[0] == 0 and np.all(np.diff(t) > 0)


def test_resumen_y_reglas_captura_buena():
    clip = sintetico.generar("fijacion", 0, 10, fps=30)
    cara = sintetico.a_tabla_cara(clip)
    f = features.resumen_captura(cara, 30.0, np.tile([120.0, 35.0, 1500.0], (cara.n, 1)))
    assert f["pct_rostro"] == 100.0 and f["razon_fps"] == pytest.approx(1.0, abs=0.01)
    cal = rules.evaluar(f)
    assert cal.valida and cal.motivos == []


def test_reglas_dan_motivos_claros():
    f = {"pct_rostro": 50.0, "brillo_ojos": 10.0, "nitidez_ojos": 2.0}
    cal = rules.evaluar(f)
    assert not cal.valida
    assert "Rostro fuera de cuadro o no detectado" in cal.motivos
    assert "Poca luz" in cal.motivos and "Imagen borrosa" in cal.motivos


def test_sin_rostro_es_invalida():
    cal = rules.evaluar({})
    assert not cal.valida


def test_platt_recupera_parametros(rng):
    d = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(1.5 * d - 0.5)))).astype(int)
    a, b = model.ajustar_platt(d, y)
    assert a == pytest.approx(1.5, abs=0.1) and b == pytest.approx(-0.5, abs=0.1)


def test_umbral_rechaza_90_por_ciento_de_malas(rng):
    p = np.concatenate([rng.uniform(0, 0.6, 100), rng.uniform(0.4, 1, 100)])
    y = np.r_[np.zeros(100), np.ones(100)]
    t, malas, buenas = model.elegir_umbral(p, y)
    assert malas >= 0.9
    assert np.mean(p[y == 0] < t) == pytest.approx(malas)
    assert np.mean(p[y == 1] < t) == pytest.approx(buenas)


def test_entrenar_guardar_y_cargar(tmp_path):
    df = sintetico_calidad.generar(n_personas=20, semilla=1)
    X = df[list(features.NOMBRES)].to_numpy(float)
    m = model.entrenar(
        X, df.valida.to_numpy(int), df.persona.to_numpy(), list(features.NOMBRES), datos="sintetico"
    )
    assert m.metricas_cv["auc_roc_oof"] > 0.8  # sobre datos SINTÉTICOS, solo prueba el código
    ruta = tmp_path / "m.json"
    m.guardar(ruta)
    m2 = model.ModeloCalidad.cargar(ruta)
    np.testing.assert_allclose(m2.probabilidad_valida(X), m.probabilidad_valida(X))
    # una captura muy oscura debe dar "luz" entre los motivos
    x = X[df.valida.to_numpy()][0].copy()
    x[list(features.NOMBRES).index("pct_rostro")] = 20.0
    assert "Rostro fuera de cuadro o no detectado" in m.motivos(x)


def test_lightgbm_cv_corre():
    pytest.importorskip("lightgbm")
    df = sintetico_calidad.generar(n_personas=15, semilla=2)
    auc = model.auc_lightgbm_cv(
        df[list(features.NOMBRES)].to_numpy(float), df.valida.to_numpy(int), df.persona.to_numpy()
    )
    assert 0.5 < auc <= 1.0


def test_reglas_dan_codigos_alineados_con_los_motivos():
    cal = rules.evaluar({"pct_rostro": 50.0, "brillo_ojos": 10.0, "nitidez_ojos": 2.0})
    assert cal.codigos == ["FACE_LOST", "LOW_LIGHT", "BLUR"]
    assert len(cal.codigos) == len(cal.motivos)
    assert rules.evaluar({"pct_rostro": 100.0, "brillo_ojos": 250.0}).codigos == ["HIGH_LIGHT"]
    assert rules.evaluar({}).codigos == ["FACE_NOT_EVALUATED"]


def test_cada_regla_tiene_codigo_unico_por_mensaje():
    por_mensaje = {}
    for r in rules.REGLAS:
        assert r.codigo, f"La regla '{r.mensaje}' no tiene código"
        assert por_mensaje.setdefault(r.mensaje, r.codigo) == r.codigo
    assert len({r.codigo for r in rules.REGLAS}) == len(rules.REGLAS)


def test_calidad_rechaza_codigos_desalineados():
    from neuroscan_cv.schema import Calidad

    with pytest.raises(ValueError, match="codigos"):
        Calidad(valida=False, motivos=["a", "b"], codigos=["X"])
    # sin códigos (JSON viejo) sigue siendo válido
    assert Calidad(valida=False, motivos=["a"]).codigos == []


# Copia literal de los umbrales del JSON: mover uno debe ser una decisión explícita.
REGLAS_ESPERADAS = [
    ("pct_rostro", 90.0, None, "Rostro fuera de cuadro o no detectado", "FACE_LOST"),
    ("brillo_ojos", 40.0, None, "Poca luz", "LOW_LIGHT"),
    ("brillo_ojos", None, 235.0, "Demasiada luz o contraluz", "HIGH_LIGHT"),
    ("contraste_ojos", 8.0, None, "Poco contraste en los ojos", "LOW_CONTRAST"),
    ("nitidez_ojos", 250.0, None, "Imagen borrosa", "BLUR"),
    ("distancia_ojos_px", 60.0, None, "Rostro muy lejos de la cámara", "FACE_FAR"),
    ("giro_cabeza_abs_deg", None, 20.0, "Cabeza girada", "HEAD_TURNED"),
    ("pct_ojos_abiertos", 80.0, None, "Ojos cerrados demasiado tiempo", "EYES_CLOSED"),
    ("razon_fps", 0.8, None, "La cámara grabó menos cuadros de los esperados", "LOW_FPS"),
    ("fraccion_perdidos", None, 0.05, "Se perdieron cuadros", "DROPPED_FRAMES"),
    ("temblor_camara", None, 0.02, "La cámara se movió", "CAMERA_MOTION"),
]


def test_reglas_del_json_tienen_los_valores_acordados():
    assert rules.RUTA_REGLAS.exists()
    esperadas = tuple(rules.Regla(*r) for r in REGLAS_ESPERADAS)
    assert rules.cargar_reglas() == esperadas
    assert rules.REGLAS == esperadas
    assert rules.REGLAS_RESPALDO == esperadas


def test_reglas_usan_respaldo_solo_si_falta_el_archivo(tmp_path):
    assert rules.cargar_reglas(tmp_path / "no_existe.json") == rules.REGLAS_RESPALDO
    malo = tmp_path / "malo.json"
    for texto in ("{", "{}", '{"reglas": []}', '{"reglas": [{"caracteristica": "x"}]}'):
        malo.write_text(texto, encoding="utf-8")
        with pytest.raises(ValueError, match="Reglas de calidad"):
            rules.cargar_reglas(malo)


def test_copia_de_reglas_para_kotlin_al_dia():
    raiz = Path(__file__).resolve().parents[3]
    copia = raiz / "android/cv-core/src/test/resources/paridad/calidad_reglas.json"
    assert json.loads(copia.read_text(encoding="utf-8")) == json.loads(
        rules.RUTA_REGLAS.read_text(encoding="utf-8")
    ), "Corre scripts/exportar_paridad_kotlin.py"


@pytest.mark.parametrize(
    "forma", [(1, 9), (9, 1), (2, 5), (3, 3), (17, 64), (60, 160), (121, 77), (240, 320)]
)
def test_laplaciano_equivale_a_scipy(forma, rng):
    for g in (rng.uniform(0, 255, forma), rng.integers(0, 256, forma).astype(float)):
        np.testing.assert_allclose(features.laplaciano(g), laplace(g), rtol=0, atol=1e-9)


def test_caracteristicas_cuadro_coinciden_con_scipy(rng):
    puntos = np.full((478, 3), np.nan)
    puntos[[33, 263, 159, 145, 386, 374], :2] = [
        [90, 100],
        [230, 100],
        [110, 92],
        [110, 108],
        [210, 92],
        [210, 108],
    ]
    for pts in (None, puntos):
        for _ in range(5):
            img = rng.integers(0, 256, (240, 320, 3)).astype(np.uint8)
            y0, y1, x0, x1 = features.roi_ojos(pts, 320, 240)
            g = features.gris(img[y0:y1, x0:x1])
            esperado = (g.mean(), g.std(), laplace(features.reducir_a_ancho(g)).var())
            np.testing.assert_allclose(
                features.caracteristicas_cuadro(img, pts), esperado, rtol=0, atol=1e-9
            )


def test_reducir_a_ancho_promedia_por_area():
    g = np.arange(32.0).reshape(4, 8)
    esperado = g.reshape(2, 2, 4, 2).mean(axis=(1, 3))
    # 4x8 a ancho 4: cada píxel nuevo es la media exacta de un bloque de 2x2 (alto mínimo 3)
    np.testing.assert_allclose(
        features._pesos_area(4, 2) @ g @ features._pesos_area(8, 4).T, esperado
    )
    for forma, sale in (((123, 213), (37, 64)), ((26, 78), (21, 64)), ((3, 200), (3, 64))):
        r = features.reducir_a_ancho(np.full(forma, 77.0))
        assert r.shape == sale
        np.testing.assert_allclose(r, 77.0)  # no cambia el brillo


def _ojos(distancia, sigma_rel, rng, grande=640):
    """Dos ojos sintéticos a ``distancia`` px entre esquinas, con ruido de sensor."""
    yy, xx = np.mgrid[: int(0.42 * grande), : int(1.3 * grande)].astype(float)
    g = np.full(xx.shape, 150.0)
    for cx in (0.315 * grande, 0.985 * grande):
        cy = 0.23 * grande
        u = (xx - cx) / (0.165 * grande)
        ojo = np.abs(yy - cy) < 0.075 * grande * np.sqrt(np.clip(1 - u**2, 0, 1))
        r = np.hypot(xx - cx, yy - cy)
        g[ojo] = 210.0
        g[ojo & (r < 0.058 * grande)] = 75.0
        g[ojo & (r < 0.024 * grande)] = 12.0
    if sigma_rel:
        g = gaussian_filter(g, sigma_rel * grande)
    k = distancia / grande
    alto, ancho = round(g.shape[0] * k), round(g.shape[1] * k)
    g = features._pesos_area(g.shape[0], alto) @ g @ features._pesos_area(g.shape[1], ancho).T
    rgb = np.repeat(g[..., None], 3, axis=-1) + rng.normal(0, 3, (alto, ancho, 3))
    return features.gris(np.clip(np.round(rgb), 0, 255))


def test_nitidez_depende_poco_de_la_distancia_y_separa_lo_borroso(rng):
    def nitidez(g):
        return features.laplaciano(features.reducir_a_ancho(g)).var()

    distancias = (60, 100, 160, 320)
    nitidas = [_ojos(d, 0.0, rng) for d in distancias]
    borrosas = [_ojos(d, 0.03, rng) for d in distancias]
    nueva = [nitidez(g) for g in nitidas]
    anterior = [features.laplaciano(g).var() for g in nitidas]
    assert max(nueva) / min(nueva) < 2.5
    assert max(nueva) / min(nueva) < 0.7 * max(anterior) / min(anterior)
    umbral = next(r.minimo for r in rules.REGLAS if r.codigo == "BLUR")
    assert max(nitidez(g) for g in borrosas) < umbral < min(nueva)


def test_modelo_sintetico_rechaza_rostro_ausente_aunque_haya_nitidez():
    """Con la escala anterior de nitidez, una imagen nítida tapaba cualquier otro defecto."""
    ruta = Path(__file__).resolve().parents[2] / "models" / "calidad_SINTETICO.json"
    m = model.ModeloCalidad.cargar(ruta)
    x = {k: media for k, (media, _) in sintetico_calidad.BUENA.items()}
    assert m.probabilidad_valida(np.array([[x[v] for v in m.variables]]))[0] >= m.umbral
    x["pct_rostro"] = 50.0
    assert m.probabilidad_valida(np.array([[x[v] for v in m.variables]]))[0] < m.umbral


@pytest.mark.parametrize(
    ("defecto", "valor"),
    [
        ("pct_rostro", 50.0),
        ("giro_cabeza_abs_deg", 35.0),
        ("pct_ojos_abiertos", 60.0),
        ("razon_fps", 0.5),
        ("fraccion_perdidos", 0.35),  # con 0.2 y lo demás perfecto aún acepta (evaluacion.md)
        ("temblor_camara", 0.05),
        ("nitidez_ojos", 35.0),
    ],
)
def test_modelo_incluido_no_deja_que_lo_bueno_tape_un_defecto(defecto, valor):
    """Una suma lineal sin topes aceptaba una cabeza girada si la imagen era muy nítida."""
    m = model.ModeloCalidad.cargar(
        Path(__file__).resolve().parents[2] / "models" / "calidad_SINTETICO.json"
    )
    perfecta = {
        "brillo_ojos": 190.0,
        "contraste_ojos": 50.0,
        "nitidez_ojos": 3300.0,
        "pct_rostro": 100.0,
        "distancia_ojos_px": 230.0,
        "giro_cabeza_abs_deg": 0.0,
        "pct_ojos_abiertos": 100.0,
        "razon_fps": 1.0,
        "fraccion_perdidos": 0.0,
        "temblor_camara": 0.0,
    }

    def acepta(x):
        return m.probabilidad_valida(np.array([[x[v] for v in m.variables]]))[0] >= m.umbral

    assert acepta(perfecta)
    assert not acepta(perfecta | {defecto: valor})


def test_topes_se_guardan_y_un_modelo_viejo_sin_topes_carga(tmp_path):
    variables = ["nitidez_ojos", "giro_cabeza_abs_deg", "brillo_ojos"]
    X = np.array([[100.0, 1, 50], [200, 2, 60], [300, 3, 70], [400, 4, 80], [9, 99, 9]])
    lo, hi = model.calcular_topes(X, np.array([1, 1, 1, 1, 0]), variables)
    assert hi[0] == pytest.approx(175.0) and lo[1] == pytest.approx(3.25)  # la mala no cuenta
    assert np.isinf([hi[1], lo[0], hi[2], lo[2]]).all()  # el brillo no lleva tope
    m = model.ModeloCalidad(
        variables, np.zeros(3), np.ones(3), np.array([1.0, -1, 0]), 0.0, 1.0, 0.0, 0.5
    )
    sin_topes = m.decision(np.array([[1000.0, 0.0, 0.0]]))[0]
    m.limite_inf, m.limite_sup = lo, hi
    assert m.decision(np.array([[1000.0, 0.0, 0.0]]))[0] == pytest.approx(175.0 - 3.25)
    ruta = tmp_path / "m.json"
    m.guardar(ruta)
    assert "Infinity" not in ruta.read_text(encoding="utf-8")
    m2 = model.ModeloCalidad.cargar(ruta)
    np.testing.assert_array_equal(m2.limite_inf, lo)
    np.testing.assert_array_equal(m2.limite_sup, hi)
    d = json.loads(ruta.read_text(encoding="utf-8"))
    del d["limite_inf"], d["limite_sup"]  # formato 0.1.0
    ruta.write_text(json.dumps(d), encoding="utf-8")
    viejo = model.ModeloCalidad.cargar(ruta)
    assert viejo.decision(np.array([[1000.0, 0.0, 0.0]]))[0] == pytest.approx(sin_topes)


def test_contraluz_en_un_recorte_es_igual_a_recortar_despues(rng):
    img = _imagen(rng)
    entero = augment.contraluz(img, 0.7)[40:120, 60:200]
    np.testing.assert_array_equal(
        augment.contraluz(img[40:120, 60:200], 0.7, (240, 320), (40, 60)), entero
    )


def test_cada_defecto_simulado_mueve_la_caracteristica_que_debe():
    """Las características se miden en la imagen y los puntos, no se suponen."""
    persona = sintetico_capturas.crear_persona(4)
    buena = sintetico_capturas.simular_captura(persona, 0)
    assert set(buena) == set(features.NOMBRES) and np.isfinite(list(buena.values())).all()
    for defecto, (variable, factor) in {
        "oscuro": ("brillo_ojos", 0.5),
        "contraluz": ("nitidez_ojos", 0.5),
        "desenfoque": ("nitidez_ojos", 0.5),
        "movimiento": ("nitidez_ojos", 0.5),
        "fuera_de_cuadro": ("pct_rostro", 0.85),
        "lejos": ("distancia_ojos_px", 0.7),
        "ojos_cerrados": ("pct_ojos_abiertos", 0.9),
        "fps_bajo": ("razon_fps", 0.8),
        "cabeza_girada": ("giro_cabeza_abs_deg", 2.0),
        "cuadros_perdidos": ("fraccion_perdidos", 4.0),
        "temblor": ("temblor_camara", 5.0),
    }.items():
        mala = sintetico_capturas.simular_captura(persona, 0, (defecto,))
        razon = mala[variable] / max(buena[variable], 1e-3)
        assert razon < factor if factor < 1 else razon > factor, (defecto, razon)


def test_capturas_simuladas_reproducibles_y_sin_personas_repetidas():
    a = sintetico_capturas.generar(2, 3, semilla=5, procesos=1)
    b = sintetico_capturas.generar(2, 3, semilla=5, procesos=2)
    assert a.equals(b)
    otra = sintetico_capturas.generar(2, 3, semilla=6, procesos=1)
    assert not set(a.persona) & set(otra.persona) and not set(a.piel_luma) & set(otra.piel_luma)
    assert a.sintetico.all()


def test_dibujo_tiene_una_nitidez_parecida_a_la_de_una_foto():
    """Referencia: la foto pública de prueba da 1232 a 164 px entre ojos y 871 a 81 px."""
    for d, foto in ((164.0, 1232.0), (81.0, 871.0)):
        medidas = []
        for i in range(8):
            persona = sintetico_capturas.crear_persona(i)
            g = features.gris(sintetico_capturas.dibujar(persona, d, (320, 192)))
            y0, x0 = int(192 - 0.36 * d), int(320 - 0.65 * d)
            zona = g[y0 : int(192 + 0.36 * d), x0 : int(320 + 0.65 * d)]
            medidas.append(features.laplaciano(features.reducir_a_ancho(zona)).var())
        assert 0.5 * foto < np.median(medidas) < 2 * foto
