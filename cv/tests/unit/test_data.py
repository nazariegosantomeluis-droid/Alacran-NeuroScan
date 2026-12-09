import json

import numpy as np
import pandas as pd
import pytest

from neuroscan_cv.data import avatar, catalog, labelstudio, sintetico, splits


def test_particiones_sin_fugas_y_reproducibles():
    grupos = np.repeat([f"P{i}" for i in range(23)], np.arange(1, 24))
    a = splits.asignar_pliegues(grupos, 5, semilla=3)
    b = splits.asignar_pliegues(grupos, 5, semilla=3)
    np.testing.assert_array_equal(a, b)
    splits.verificar_sin_fugas(grupos, a)
    cargas = np.bincount(a)
    assert cargas.max() - cargas.min() <= 23  # balanceadas por filas
    with pytest.raises(AssertionError):
        splits.verificar_sin_fugas(np.array(["A", "A"]), np.array([0, 1]))
    with pytest.raises(ValueError):
        splits.asignar_pliegues(["A", "B"], 5)


def test_catalogo(tmp_path):
    filas = [
        catalog.FilaCatalogo(id=f"c{i}", fuente="sintetico", grupo=f"g{i % 2}") for i in range(4)
    ]
    df = catalog.construir(filas)
    catalog.guardar(df, tmp_path / "cat.parquet")
    assert len(catalog.cargar(tmp_path / "cat.parquet")) == 4
    with pytest.raises(ValueError):
        catalog.construir(filas + [filas[0]])


def test_alinear_verdad(tmp_path):
    ruta = tmp_path / "v.csv"
    t = np.arange(0, 2, 0.001)
    pd.DataFrame(
        {
            "t_s": t,
            "ojo_x_deg": 3 * t,
            "ojo_y_deg": 0 * t,
            "estimulo_x_deg": 0 * t,
            "estimulo_y_deg": 0 * t,
            "evento": ["intrusion" if i == 500 else "" for i in range(len(t))],
        }
    ).to_csv(ruta, index=False)
    v = avatar.alinear(avatar.leer_verdad(ruta), np.arange(0, 2.5, 1 / 30))
    ok = np.isfinite(v.ojo_x)
    np.testing.assert_allclose(v.ojo_x[ok], 3 * v.t_s[ok], atol=1e-9)
    assert not ok[-1]  # fuera del rango de la verdad
    assert v.t_intrusiones.tolist() == pytest.approx([0.5])


def test_label_studio_y_kappa(tmp_path):
    tareas = []
    for i, (a, b) in enumerate(
        [
            ("valida", "valida"),
            ("no_valida", "no_valida"),
            ("valida", "no_valida"),
            ("valida", "valida"),
        ]
    ):
        tareas.append(
            {
                "id": i,
                "data": {"captura_id": f"c{i}"},
                "annotations": [
                    {"completed_by": 1, "result": [{"value": {"choices": [a]}}]},
                    {"completed_by": {"email": "x@y"}, "result": [{"value": {"choices": [b]}}]},
                ],
            }
        )
    ruta = tmp_path / "ls.json"
    ruta.write_text(json.dumps(tareas))
    df = labelstudio.leer(ruta)
    assert len(df) == 8
    k, n = labelstudio.kappa(df, "1", "x@y")
    assert n == 4 and k == pytest.approx(0.5)


def test_generador_sintetico_basico():
    c = sintetico.generar("fijacion", 0, 5, fps=30, ruido_deg=0)
    assert c.sintetico and not c.eventos and np.all(c.ojo_x == 0)
    s = sintetico.generar("sacadas", 0, 10, fps=60, amplitud_deg=10)
    assert all(abs(e.amplitud - 10) < 1e-9 for e in s.eventos[1:]) and not s.intrusiones
    clip, est = sintetico.protocolo_guiado("swj", fps=30)
    assert set(est.bloque) == {"fijacion", "persecucion_h", "persecucion_v"}
    assert len(est) == len(clip.t_s) and np.all(np.diff(clip.t_s) > 0)
