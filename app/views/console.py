from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd

from app.models.data import TargetSummary
from app.models.persistence import ArtifactPaths


class ConsoleView:
    def __init__(self):
        self._separator = "=" * 70

    def show_header(self) -> None:
        print(self._separator)
        print("SISTEMA DE PREVISÃO DE RETENÇÃO DE ESTUDANTES")
        print(self._separator)

    def show_section(self, title: str) -> None:
        print(f"\n{title}")
        print(self._separator)

    def show_message(self, message: str) -> None:
        print(message)

    def show_data_summary(self, total_rows: int, target_summary: TargetSummary) -> None:
        print(f"Dados gerados: {total_rows} registros")
        print("Distribuição do target:")
        print(f"  - Retidos: {target_summary.retained_count} ({target_summary.retained_pct:.1f}%)")
        print(
            f"  - Não retidos: {target_summary.not_retained_count} "
            f"({target_summary.not_retained_pct:.1f}%)"
        )

    def show_feature_summary(self, numeric_cols, categorical_cols) -> None:
        print(f"Features numéricas: {len(numeric_cols)}")
        print(f"Features categóricas: {len(categorical_cols)}")

    def show_split_summary(self, train_size: int, test_size: int) -> None:
        print("Dados divididos com sucesso:")
        print(f"  - Treino: {train_size} amostras")
        print(f"  - Teste: {test_size} amostras")

    def show_training_summary(
        self,
        model_type: str,
        best_params: Dict[str, object],
        best_score: float,
        cv_scores: np.ndarray,
    ) -> None:
        print(f"Treinamento concluído: {model_type.upper()}")
        print(f"Melhores parâmetros: {best_params}")
        print(f"ROC AUC (Grid Search): {best_score:.4f}")
        print(
            "ROC AUC (Cross-Validation): "
            f"{cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})"
        )

    def show_metrics(self, metrics: Dict[str, float]) -> None:
        print("\nMétricas de Avaliação:")
        for name, value in metrics.items():
            print(f"  {name:20s}: {value:.4f}")

    def show_confusion_matrix(self, confusion) -> None:
        print("\nMatriz de Confusão:")
        print(f"  TN: {confusion[0, 0]:4d} | FP: {confusion[0, 1]:4d}")
        print(f"  FN: {confusion[1, 0]:4d} | TP: {confusion[1, 1]:4d}")

    def show_classification_report(self, report: str) -> None:
        print("\nRelatório de Classificação:")
        print(report)

    def show_top_features(self, top_features: pd.DataFrame, limit: int = 10) -> None:
        print("\nPrincipais features por importância:")
        for _, row in top_features.head(limit).iterrows():
            print(f"  {row['feature']:30s}: {row['coefficient']:+.4f}")

    def show_artifact_paths(self, artifacts: ArtifactPaths, plots_generated: bool) -> None:
        print("\nArquivos gerados:")
        print(f"  - Modelo: {artifacts.model_path}")
        print(f"  - Métricas: {artifacts.metrics_path}")
        print(f"  - Dataset: {artifacts.dataset_path}")
        if plots_generated:
            plots_dir = os.path.dirname(artifacts.model_path)
            print(f"  - Gráficos: {os.path.join(plots_dir, 'feature_importance.png')}")
            print(f"  - Gráficos: {os.path.join(plots_dir, 'roc_curve.png')}")

    def show_success(self) -> None:
        print("\nPipeline concluído com sucesso!")

