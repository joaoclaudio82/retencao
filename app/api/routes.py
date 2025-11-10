from __future__ import annotations

from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    SinglePredictRequest,
    SinglePredictResponse,
    TrainRequest,
    TrainResponse,
)
from app.models.data import generate_realistic_data, summarize_target
from app.models.evaluation import compute_feature_importance, evaluate_model
from app.models.persistence import load_model_artifacts, save_model_artifacts
from app.models.preprocessing import prepare_data
from app.models.training import train_model
from app.views.plotter import PlotView


router = APIRouter()

DEFAULT_MODEL_PATH = "models/retention_model_v2.pkl"


def _load_model(model_path: str | None):
    path = model_path or DEFAULT_MODEL_PATH
    try:
        model, metadata = load_model_artifacts(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    metadata["model_path"] = path
    return model, metadata


@router.post("/train", response_model=TrainResponse)
def train_model_endpoint(request: TrainRequest) -> TrainResponse:
    df = generate_realistic_data(n=request.n_samples)
    target_summary = summarize_target(df)

    X_train, X_test, y_train, y_test, numeric_cols, categorical_cols = prepare_data(
        df, test_size=request.test_size
    )

    training_result = train_model(
        X_train,
        y_train,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        model_type=request.model,
    )

    evaluation_result = evaluate_model(training_result.model, X_test, y_test)

    top_features_df = compute_feature_importance(
        training_result.model, training_result.feature_names
    )

    if not request.skip_plots:
        plot_view = PlotView(request.output_dir)
        plot_view.save_feature_importance(top_features_df)
        plot_view.save_roc_curve(y_test, evaluation_result.y_prob)

    artifacts = save_model_artifacts(
        training_result.model,
        training_result.feature_names,
        evaluation_result.metrics,
        output_dir=request.output_dir,
    )

    df.to_csv(artifacts.dataset_path, index=False)

    metrics_serializable = {
        key: float(value) if isinstance(value, (np.floating, np.int64)) else value
        for key, value in evaluation_result.metrics.items()
    }

    response = TrainResponse(
        message="Treinamento concluído com sucesso.",
        params=request,
        metrics=metrics_serializable,
        artifacts={
            "model_path": artifacts.model_path,
            "metrics_path": artifacts.metrics_path,
            "dataset_path": artifacts.dataset_path,
            "features": training_result.feature_names,
        },
        target_distribution={
            "retidos": target_summary.retained_count,
            "nao_retidos": target_summary.not_retained_count,
            "retidos_pct": target_summary.retained_pct,
            "nao_retidos_pct": target_summary.not_retained_pct,
        },
        confusion_matrix=evaluation_result.confusion.tolist(),
        classification_report=evaluation_result.report,
        trained_at=datetime.utcnow(),
    )
    return response


def _predict_dataframe(model, data: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame(data)
    try:
        probabilities = model.predict_proba(df)[:, 1]
        predictions = model.predict(df)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Erro ao gerar previsões. Verifique se as features estão corretas. ({exc})",
        ) from exc
    return predictions, probabilities


@router.post("/predict/single", response_model=SinglePredictResponse)
def predict_single_endpoint(request: SinglePredictRequest) -> SinglePredictResponse:
    model, metadata = _load_model(request.model_path)
    record = request.data.dict()
    predictions, probabilities = _predict_dataframe(model, [record])

    return SinglePredictResponse(
        predicted_class=int(predictions[0]),
        probability=float(probabilities[0]),
        raw_output={
            "probabilities": [float(probabilities[0]), float(1 - probabilities[0])],
        },
        metadata=metadata,
    )


@router.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch_endpoint(request: BatchPredictRequest) -> BatchPredictResponse:
    model, metadata = _load_model(request.model_path)
    records = [item.dict() for item in request.data]
    predictions, probabilities = _predict_dataframe(model, records)

    responses = [
        SinglePredictResponse(
            predicted_class=int(pred),
            probability=float(prob),
            raw_output={
                "probabilities": [float(prob), float(1 - prob)],
            },
            metadata={},
        )
        for pred, prob in zip(predictions, probabilities)
    ]

    batch_metadata = dict(metadata)
    batch_metadata["count"] = len(responses)

    return BatchPredictResponse(
        predictions=responses,
        count=len(responses),
        metadata=batch_metadata,
    )

