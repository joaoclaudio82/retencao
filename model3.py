"""
Sistema de Previsão de Retenção de Estudantes - arquitetura MVC
"""

from __future__ import annotations

import argparse

from app.controllers.training_controller import PipelineArguments, TrainingController
from app.views.console import ConsoleView


def parse_args() -> PipelineArguments:
    """
    Constrói e interpreta todos os argumentos de linha de comando disponíveis para
    parametrizar o pipeline de retenção.
    """
    parser = argparse.ArgumentParser(
        description="Pipeline de previsão de retenção de estudantes.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5000,
        help="Número de registros sintéticos a serem gerados.",
    )
    parser.add_argument(
        "--model",
        choices=["logistic", "random_forest"],
        default="logistic",
        help="Tipo de modelo a ser treinado.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Diretório para salvar artefatos.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporção do conjunto de teste.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Não gerar gráficos.",
    )

    args = parser.parse_args()
    return PipelineArguments(
        n_samples=args.n_samples,
        model=args.model,
        output_dir=args.output_dir,
        test_size=args.test_size,
        skip_plots=args.skip_plots,
    )


def main() -> None:
    """
    Função orquestradora que instancia as views/controladores e dispara o pipeline
    completo seguindo o padrão MVC definido na aplicação.
    """
    pipeline_args = parse_args()
    # A view de console centraliza toda a saída textual (sem lógica de negócio).
    console_view = ConsoleView()
    # O controller coordena a interação entre modelos, visualizações e persistência.
    controller = TrainingController(console_view)
    controller.run_pipeline(pipeline_args)


if __name__ == "__main__":
    main()

