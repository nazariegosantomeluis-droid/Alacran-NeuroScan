"""Prueba de punta a punta con MediaPipe real: video -> caché -> JSON.

Se omite si mediapipe/opencv no están instalados. La segunda prueba descarga una imagen
de ejemplo pública de MediaPipe (business-person.png); si no hay red, se omite.
"""

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

from neuroscan_cv import run  # noqa: E402
from neuroscan_cv.io.video import escribir_video_prueba  # noqa: E402
from neuroscan_cv.schema import Resultado  # noqa: E402

pytestmark = pytest.mark.mediapipe

URL_ROSTRO = "https://storage.googleapis.com/mediapipe-assets/business-person.png"


def _modelos_presentes() -> bool:
    from neuroscan_cv.landmarks.mediapipe_runner import ARCHIVOS, dir_modelos

    return all((dir_modelos() / f).exists() for f in ARCHIVOS.values())


@pytest.fixture(autouse=True)
def _requiere_modelos():
    if not _modelos_presentes():
        pytest.skip("Faltan los .task: python scripts/descargar_modelos.py")


def _cli(tmp_path, video, *extra):
    salida = tmp_path / "r.json"
    codigo = run.main(
        [str(video), "--salida", str(salida), "--cache", str(tmp_path / "cache"), *extra]
    )
    assert codigo == 0
    return Resultado.model_validate(json.loads(salida.read_text()))


def test_video_sin_rostro_da_captura_no_valida(tmp_path, capsys):
    cuadros = [np.full((240, 320, 3), 30, np.uint8) for _ in range(30)]
    video = tmp_path / "negro.mp4"
    escribir_video_prueba(video, cuadros, 30.0)
    r = _cli(tmp_path, video, "--manos")
    assert not r.calidad.valida
    assert "Rostro fuera de cuadro o no detectado" in r.calidad.motivos
    assert "creada" in capsys.readouterr().out
    _cli(tmp_path, video, "--manos")
    assert "reutilizada" in capsys.readouterr().out  # la segunda corrida usa la caché


def test_video_con_rostro_real(tmp_path):
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "neuroscan_test_rostro.png"
    )
    if not cache.exists():
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL_ROSTRO, cache)
        except Exception:
            pytest.skip("Sin red para descargar la imagen de ejemplo")
    img = cv2.cvtColor(cv2.imread(str(cache)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (480, 680))
    video = tmp_path / "rostro.mp4"
    escribir_video_prueba(video, [img] * 45, 30.0)
    r = _cli(tmp_path, video)
    assert r.calidad.caracteristicas["pct_rostro"] == 100.0
    assert r.modelos["cara"]  # hash del modelo registrado
    nombres = {m.nombre for m in r.metricas}
    assert "bcea_68" in nombres and "asimetria_boca" in nombres


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["--help"])
    assert e.value.code == 0
    assert "no diagnostica" in capsys.readouterr().out
