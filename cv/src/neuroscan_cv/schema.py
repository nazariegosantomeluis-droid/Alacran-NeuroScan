"""Esquema de salida (contrato de datos propuesto) validado con Pydantic.

El JSON que produce ``python -m neuroscan_cv.run`` se valida contra ``Resultado``.
Es una propuesta: si el equipo de back end fija otro contrato, se ajusta aquí y en
``docs/metricas.md``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ESQUEMA_VERSION = "0.3.0"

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
    # Código estable (p. ej. "HAND_LOST", "POSE_LOST") cuando ``valor`` es None porque la
    # señal no alcanzó; la app lo traduce a texto. None si hay valor o no aplica.
    motivo_sin_valor: str | None = None
    # Solo métricas de pose: fracción (0-1) de los cuadros usados en que se vio cada punto.
    # La suma es el número medio de puntos; ``comparar`` la usa para saber si dos capturas
    # tienen un encuadre parecido (decisión 0002).
    cobertura_puntos: dict[str, float] | None = None

    @field_validator("cobertura_puntos")
    @classmethod
    def _cobertura_entre_0_y_1(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is not None and not all(0.0 <= f <= 1.0 for f in v.values()):
            raise ValueError("cobertura_puntos debe tener fracciones entre 0 y 1")
        return v


class Calidad(BaseModel):
    """Resultado del control de calidad de la captura."""

    model_config = ConfigDict(extra="forbid")

    valida: bool
    probabilidad_valida: float | None = Field(None, ge=0, le=1)
    motivos: list[str] = Field(default_factory=list)
    # Códigos estables, uno por motivo y en el mismo orden (LOW_LIGHT, BLUR, FACE_LOST...).
    # La app traduce los códigos; ``motivos`` queda como texto de respaldo en español.
    codigos: list[str] = Field(default_factory=list)
    caracteristicas: dict[str, float] = Field(default_factory=dict)
    # "modelo" (decidía solo el modelo) queda para leer resultados anteriores a la 0.3.0
    metodo: Literal["reglas", "reglas_y_modelo", "modelo"] = "reglas"

    @model_validator(mode="after")
    def _codigos_alineados(self) -> Calidad:
        if self.codigos and len(self.codigos) != len(self.motivos):
            raise ValueError("codigos debe tener un código por cada motivo, en el mismo orden")
        return self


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

    @model_validator(mode="after")
    def _invalida_sin_metricas(self) -> Resultado:
        if not self.calidad.valida and self.metricas:
            raise ValueError("Una captura no válida no puede traer métricas.")
        return self

    def metrica(self, nombre: str) -> Metrica:
        for m in self.metricas:
            if m.nombre == nombre:
                return m
        raise KeyError(nombre)
