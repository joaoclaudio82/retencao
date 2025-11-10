from __future__ import annotations

from datetime import datetime
from typing import List, Optional, Sequence

from pydantic import BaseModel, Field, validator


class TrainRequest(BaseModel):
    n_samples: int = Field(5000, ge=1, description="Quantidade de registros sintéticos.")
    model: str = Field("logistic", pattern="^(logistic|random_forest)$")
    output_dir: str = Field("models", description="Diretório onde artefatos serão salvos.")
    test_size: float = Field(0.2, ge=0.05, lt=0.5, description="Proporção do conjunto de teste.")
    skip_plots: bool = Field(False, description="Se verdadeiro, não gera gráficos.")


class TrainResponse(BaseModel):
    message: str
    params: TrainRequest
    metrics: dict
    artifacts: dict
    target_distribution: dict
    confusion_matrix: List[List[int]]
    classification_report: str
    trained_at: datetime


class StudentFeatures(BaseModel):
    idade: int = Field(..., ge=0)
    genero: str = Field(..., description="Valores esperados: Masculino, Feminino ou Outro.")
    regiao: str = Field(..., description="Por exemplo: Norte, Sul, Sudeste.")
    horas_estudo_semana: float = Field(..., ge=0.0)
    posts_forum: int = Field(..., ge=0)
    progresso_curso: float = Field(..., ge=0.0, le=100.0)
    media_quiz: float = Field(..., ge=0.0, le=100.0)
    dias_login_mes: int = Field(..., ge=0)
    videos_assistidos: int = Field(..., ge=0)
    exercicios_concluidos: int = Field(..., ge=0)

    class Config:
        schema_extra = {
            "example": {
                "idade": 25,
                "genero": "Feminino",
                "regiao": "Sudeste",
                "horas_estudo_semana": 12.5,
                "posts_forum": 3,
                "progresso_curso": 78.0,
                "media_quiz": 82.0,
                "dias_login_mes": 20,
                "videos_assistidos": 30,
                "exercicios_concluidos": 45,
            }
        }


class SinglePredictRequest(BaseModel):
    data: StudentFeatures
    model_path: Optional[str] = Field(
        None, description="Caminho para o arquivo de modelo (.pkl)."
    )


class SinglePredictResponse(BaseModel):
    predicted_class: int
    probability: float
    raw_output: dict
    metadata: dict


class BatchPredictRequest(BaseModel):
    data: Sequence[StudentFeatures]
    model_path: Optional[str] = Field(
        None, description="Caminho para o arquivo de modelo (.pkl)."
    )

    @validator("data")
    def _validate_length(cls, value):
        if len(value) == 0:
            raise ValueError("Lista de registros não pode estar vazia.")
        return value


class BatchPredictResponse(BaseModel):
    predictions: List[SinglePredictResponse]
    count: int
    metadata: dict

