from __future__ import annotations

from dataclasses import dataclass

from app.models.data import TargetSummary, generate_realistic_data, summarize_target
from app.models.evaluation import compute_feature_importance, evaluate_model
from app.models.persistence import ArtifactPaths, save_model_artifacts
from app.models.preprocessing import prepare_data
from app.models.training import TrainingResult, train_model
from app.views.console import ConsoleView
from app.views.plotter import PlotView


@dataclass
class PipelineArguments:
    n_samples: int = 5000
    model: str = "logistic"
    output_dir: str = "models"
    test_size: float = 0.2
    skip_plots: bool = False


class TrainingController:
    def __init__(self, console_view: ConsoleView):
        self.console = console_view

    def run_pipeline(self, args: PipelineArguments) -> None:
        self.console.show_header()

        # Geração de dados
        self.console.show_section("GERAÇÃO DE DADOS")
        df = generate_realistic_data(n=args.n_samples)
        target_summary = summarize_target(df)
        self.console.show_data_summary(len(df), target_summary)

        # Preparação dos dados
        self.console.show_section("PREPARAÇÃO DOS DADOS")
        X_train, X_test, y_train, y_test, numeric_cols, categorical_cols = prepare_data(
            df, test_size=args.test_size
        )
        self.console.show_feature_summary(numeric_cols, categorical_cols)
        self.console.show_split_summary(len(X_train), len(X_test))

        # Treinamento
        self.console.show_section("TREINAMENTO")
        training_result = train_model(
            X_train,
            y_train,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            model_type=args.model,
        )
        self.console.show_training_summary(
            args.model,
            training_result.best_params,
            training_result.best_score,
            training_result.cv_scores,
        )

        # Avaliação
        self.console.show_section("AVALIAÇÃO")
        evaluation_result = evaluate_model(training_result.model, X_test, y_test)
        self.console.show_metrics(evaluation_result.metrics)
        self.console.show_confusion_matrix(evaluation_result.confusion)
        self.console.show_classification_report(evaluation_result.report)

        # Importância das features
        top_features = compute_feature_importance(
            training_result.model, training_result.feature_names
        )
        self.console.show_top_features(top_features)

        # Gráficos
        plots_generated = False
        if not args.skip_plots:
            self.console.show_section("GRÁFICOS")
            plot_view = PlotView(args.output_dir)
            feature_plot_path = plot_view.save_feature_importance(top_features)
            roc_plot_path = plot_view.save_roc_curve(y_test, evaluation_result.y_prob)
            self.console.show_message(f"Gráfico salvo: {feature_plot_path}")
            self.console.show_message(f"Gráfico salvo: {roc_plot_path}")
            plots_generated = True

        # Persistência
        self.console.show_section("SALVAMENTO DE ARTEFATOS")
        artifacts = save_model_artifacts(
            training_result.model,
            training_result.feature_names,
            evaluation_result.metrics,
            output_dir=args.output_dir,
        )
        df.to_csv(artifacts.dataset_path, index=False)
        self.console.show_artifact_paths(artifacts, plots_generated=plots_generated)

        self.console.show_success()

