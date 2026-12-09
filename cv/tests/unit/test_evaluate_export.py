import json

from neuroscan_cv import evaluate, export


def test_evaluate_sintetico_escribe_todo(tmp_path):
    assert (
        evaluate.main(["--dataset", "avatar-sintetico", "--n", "4", "--salida", str(tmp_path)]) == 0
    )
    carpeta = next(tmp_path.iterdir())
    for f in ("por_captura.csv", "resumen.json", "config.json"):
        assert (carpeta / f).exists()
    assert "SINTÉTICOS" in json.loads((carpeta / "resumen.json").read_text())["aviso"]


def test_evaluate_calidad_sintetico(tmp_path):
    assert evaluate.main(["--dataset", "calidad-sintetico", "--salida", str(tmp_path)]) == 0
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
