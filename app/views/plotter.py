from __future__ import annotations

import os
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


class PlotView:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.style.use("seaborn-v0_8-darkgrid")

    def save_feature_importance(self, importance_df: pd.DataFrame) -> str:
        plt.figure(figsize=(10, 6))
        colors = ["green" if x > 0 else "red" for x in importance_df["coefficient"]]
        plt.barh(range(len(importance_df)), importance_df["coefficient"], color=colors, alpha=0.7)
        plt.yticks(range(len(importance_df)), importance_df["feature"])
        plt.xlabel("Coeficiente")
        plt.title("Importância das Features")
        plt.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, "feature_importance.png")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        return output_path

    def save_roc_curve(self, y_test, y_prob) -> str:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("Taxa de Falsos Positivos")
        plt.ylabel("Taxa de Verdadeiros Positivos")
        plt.title("Curva ROC - Modelo de Retenção")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        output_path = os.path.join(self.output_dir, "roc_curve.png")
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        return output_path

