"""Esquema de salida (contrato de datos propuesto) validado con Pydantic.

El JSON que produce ``python -m neuroscan_cv.run`` se valida contra ``Resultado``.
Es una propuesta: si el equipo de back end fija otro contrato, se ajusta aquí y en
``docs/metricas.md``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ESQUEMA_VERSION = "0.1.0"

Modulo = Literal["ocular", "motor", "orofacial"]


class Intervalo(BaseModel):
    """Intervalo de confianza (por defecto 95 %, bootstrap por bloques)."""

    model_config = ConfigDict(extra="forbid")

    inferior: float
    superior: float
    nivel: float = Field(0.95, gt=0, lt=1)
    metodo: str = "bootstrap_bloques"


class Metrica(BaseModel):
    """Una métrica con su unidad, valor e incertidumbre."""

    model_config = ConfigDict(extra="forbid")

    nombre: str
    modulo: Modulo
    valor: float | None
    unidad: str
    intervalo: Intervalo | None = None
    n_ventanas: int | None = None
    exploratoria: bool = False
    nota: str | None = None


class Calidad(BaseModel):
    """Resultado del control de calidad de la captura."""

    model_config = ConfigDict(extra="forbid")

    valida: bool
    probabilidad_valida: float | None = Field(None, ge=0, le=1)
    motivos: list[str] = Field(default_factory=list)
    caracteristicas: dict[str, float] = Field(default_factory=dict)
    metodo: Literal["reglas", "modelo"] = "reglas"


class Resultado(BaseModel):
    """Salida completa de una captura de 90 s."""

    model_config = ConfigDict(extra="forbid")

    esquema_version: str = ESQUEMA_VERSION
    paquete_version: str
    captura_id: str
    duracion_s: float
    fps_medido: float | None
    calidad: Calidad
    metricas: list[Metrica]
    modelos: dict[str, str] = Field(default_factory=dict)
    datos_sinteticos: bool = False
    aviso: str = (
        "Seguimiento longitudinal dentro del mismo paciente. "
        "No diagnostica ni clasifica la gravedad."
    )

    def metrica(self, nombre: str) -> Metrica:
        for m in self.metricas:
            if m.nombre == nombre:
                return m
        raise KeyError(nombre)
