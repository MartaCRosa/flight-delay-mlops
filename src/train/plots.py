"""Performance plots of a trained model, logged with each run by train.py (plots/ in the run's artifacts).

    learning_curve           mlogloss per tree on train and validation: overfitting, and where early stopping cut
    confusion_matrix         counts and share of each true class: which delays are confused with which
    f1_by_month              macro-F1 of each test month: is the performance stable in time
"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

# Figures are made with Figure() instead of pyplot: no display needed (containers), nothing kept open in memory


# Used to see whether the trees still improve the validation loss, and how far train and validation are apart
def learning_curve(evals_result: dict, best_iteration: int) -> Figure:
    fig = Figure(figsize=(7, 4.5))
    ax = fig.subplots()
    for key, name in zip(evals_result, ("train (sample)", "validation")):
        ax.plot(evals_result[key]["mlogloss"], label=name)
    ax.axvline(best_iteration, ls="--", color="gray", label=f"best iteration ({best_iteration})")
    ax.set(xlabel="trees", ylabel="mlogloss (class-weighted)", title="Learning curve")
    ax.legend()
    fig.tight_layout()
    return fig


# Used to see which classes are confused with which (left: counts, right: each row sums to 1, recall on the diagonal)
def confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, labels: dict[int, str]) -> Figure:
    fig = Figure(figsize=(12, 4.8))
    axes = fig.subplots(1, 2)
    for ax, normalize, fmt, title in zip(axes, (None, "true"), (",d", ".2f"), ("Counts", "Share of each true class")):
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=list(labels), display_labels=list(labels.values()),
            normalize=normalize, values_format=fmt, cmap="Blues", colorbar=False, ax=ax,
        )
        ax.set_title(f"Test months: {title.lower()}")
    fig.tight_layout()
    return fig


# Used to see whether the performance holds over the test months (a drop in the last months = the model ages)
def f1_by_month(y_true: pd.Series, y_pred: np.ndarray, ym: pd.Series, classes: list[int]) -> Figure:
    df = pd.DataFrame({"true": np.asarray(y_true), "pred": y_pred, "ym": np.asarray(ym)})
    months = sorted(df["ym"].unique())
    f1 = [f1_score(d["true"], d["pred"], labels=classes, average="macro") for _, d in df.groupby("ym")]
    baseline = [f1_score(d["true"], np.full(len(d), classes[0]), labels=classes, average="macro") for _, d in df.groupby("ym")]
    x = np.arange(len(months))
    fig = Figure(figsize=(max(5, 1.2 * len(months)), 4))
    ax = fig.subplots()
    ax.bar(x, f1, label="model")
    ax.plot(x, baseline, "k_", ms=30, mew=2, label="always on_time")
    for xi, v in zip(x, f1):
        ax.annotate(f"{v:.3f}", (xi, v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{m // 100}-{m % 100:02d}" for m in months])
    ax.set(ylabel="macro-F1", ylim=(0, 1), title="Test months: macro-F1 per month")
    ax.legend()
    fig.tight_layout()
    return fig
