import json

import numpy as np
import pytest

from neuroscan_cv import evaluate, export
from neuroscan_cv.data import sintetico_motor


def test_evaluate_sintetico_escribe_todo(tmp_path):
    assert (
        evaluate.main(["--dataset", "avatar-sintetico", "--n", "4", "--salida", str(tmp_path)]) == 0
    )
    carpeta = next(tmp_path.iterdir())
    for f in ("por_captura.csv", "resumen.json", "config.json"):
        assert (carpeta / f).exists()
    assert "SINTÉTICOS" in json.loads((carpeta / "resumen.json").read_text())["aviso"]


def test_evaluate_calidad_sintetico(tmp_path):
    assert (
        evaluate.main(["--dataset", "calidad-sintetico", "--n", "8", "--salida", str(tmp_path)])
        == 0
    )
    carpeta = next(tmp_path.iterdir())
    assert (carpeta / "modelo_calidad_SINTETICO.json").exists()


def test_datos_reales_sin_catalogo_no_inventa(tmp_path, capsys):
    assert evaluate.main(["--dataset", "fantoma", "--catalogo", str(tmp_path / "no.parquet")]) == 3
    assert "Todavía no hay datos reales" in capsys.readouterr().err


def test_emparejar_eventos_por_intervalo():
    from neuroscan_cv.data.sintetico import EventoVerdad
    from neuroscan_cv.ocular.saccades import Sacada

    ver = [EventoVerdad(1.0, 1.05, 1, 0, True), EventoVerdad(3.0, 3.05, 1, 0, True)]
    det = [
        Sacada(0, 1, 1.02, 1.04, 1, 0, 1),
        Sacada(0, 1, 1.03, 1.05, 1, 0, 1),
        Sacada(0, 1, 5.0, 5.1, 1, 0, 1),
    ]
    assert evaluate.emparejar_eventos(det, ver) == (1, 1, 1)


def test_export(tmp_path):
    assert export.main(["savgol", "--fs", "30", "--salida", str(tmp_path)]) == 0
    d = json.loads((tmp_path / "savgol.json").read_text())
    # a 30 cuadros/s y 3 muestras, la derivada es la diferencia central: (x[k+1]-x[k-1])·15
    assert d[0]["ventana_muestras"] == 3
    assert [round(c, 9) for c in d[0]["derivada"]] == [-15.0, 0.0, 15.0]


def test_evaluate_motor_sintetico_escribe_todo(tmp_path):
    args = ["--dataset", "motor-sintetico", "--n", "3", "--fps", "30", "--salida", str(tmp_path)]
    assert evaluate.main(args) == 0
    (carpeta,) = tmp_path.iterdir()
    r = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    assert "SINTÉTICOS" in r["aviso"]
    assert set(r["toques"]) == set(evaluate.ESCENARIOS_TOQUES)
    assert set(r["actividad"]) == set(evaluate.ESCENARIOS_ACTIVIDAD)
    # el resumen no esconde lo que falla
    fallan = [
        k for d in (r["toques"], r["actividad"]) for k, v in d.items() if not v["cumple_meta"]
    ]
    assert len(fallan) == len(r["no_cumplen"])
    for k in (
        "base (3 toques/s)",
        "lento (1 toque/s)",
        "rápido (6 toques/s)",
        "mano fuera 50 %",
        "mano quieta",
    ):
        assert r["toques"][k]["cumple_meta"], k
    for k in ("quieto", "moderado (1.0)", "rápido (2.0)", "sin hombros"):
        assert r["actividad"][k]["cumple_meta"], k
    # sin mano suficiente no hay número que evaluar, tampoco un 0
    assert r["toques"]["mano fuera 50 %"]["error_toques_mediano"] is None


def test_emparejar_toques_uno_a_uno():
    ver = np.array([1.0, 2.0, 3.0])
    assert evaluate.emparejar_toques(ver + 0.05, ver) == (3, 0, 0)
    # dos detecciones junto a un toque: una acierta y la otra es falsa; faltó el tercero
    assert evaluate.emparejar_toques(np.array([0.98, 1.02, 2.0]), ver) == (2, 1, 1)
    assert evaluate.emparejar_toques(np.array([]), ver) == (0, 0, 3)
    assert evaluate.emparejar_toques(ver, np.array([])) == (0, 3, 0)


def test_generadores_motores_cumplen_su_propia_verdad():
    """La verdad se revisa sin usar el motor: si estuviera mal, la evaluación no valdría."""
    c = sintetico_motor.generar_toques(3, ruido_px=0.0, decremento=-0.5)
    p = c.manos.puntos[:, 0]
    apertura = (p[:, 8, 0] - p[:, 4, 0]) / sintetico_motor.MANO_PX
    en_toque = np.interp(c.t_toques, c.manos.t_s, apertura)
    assert en_toque.max() < 0.08  # cerrada (0.05) en cada instante de contacto
    medios = np.interp((c.t_toques[1:] + c.t_toques[:-1]) / 2, c.manos.t_s, apertura) - 0.05
    assert medios[-1] / medios[0] == pytest.approx(0.5, abs=0.03)

    a = sintetico_motor.generar_actividad(3, velocidad=1.0, fraccion_activa=0.3, ruido_px=0.0)
    x = a.cuerpo.puntos[:, 0, 0, 0] / sintetico_motor.HOMBROS_PX
    v = np.abs(np.diff(x)) / np.diff(a.cuerpo.t_s)
    assert np.median(v[: int(0.3 * len(v)) - 1]) == pytest.approx(1.0)
    assert a.porcentaje == pytest.approx(30, abs=0.5) and a.indice == 0.0

    fuera = sintetico_motor.generar_toques(3, fuera=0.25)
    assert 0.65 < fuera.manos.presente[:, 0].mean() <= 0.75
    assert len(sintetico_motor.generar_toques(3, perdidos=0.3).manos.t_s) < 0.8 * 900
