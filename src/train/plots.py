"""Performance plots of a trained model, logged with each run by train.py (plots/ in the run's artifacts).

    learning_curve           mlogloss per tree on train and validation: overfitting, and where early stopping cut
    confusion_matrix         counts and share of each true class: which delays are confused with which
    precision_recall         one curve per class (one-vs-rest) with its average precision: the trade-off available
                             by changing the decision rule, beyond the single point the F1 sees
    probability_histograms   predicted probability of each class, split by the true class: how well they separate
    f1_by_month              macro-F1 of each test month: is the performance stable in time
    feature_importance       gain of each feature (the 3 target-encoded columns of a categorical feature summed)
"""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, f1_score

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


# Used to see, for each class against the others, what precision each level of recall costs
def precision_recall(y_true: pd.Series, proba: np.ndarray, labels: dict[int, str]) -> Figure:
    fig = Figure(figsize=(6.5, 5))
    ax = fig.subplots()
    y = np.asarray(y_true)
    for c, name in labels.items():
        PrecisionRecallDisplay.from_predictions(y == c, proba[:, c], name=name, ax=ax)
        ax.axhline((y == c).mean(), ls=":", lw=1, color=ax.lines[-1].get_color())   # a random model's precision
    ax.set(title="Test months: precision-recall per class (dotted: random)", xlim=(0, 1), ylim=(0, 1.02),
           xlabel="recall (of the class)", ylabel="precision (of the class)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return fig


# Used to see how well the probability of each class separates the flights of that class from the others
def probability_histograms(y_true: pd.Series, proba: np.ndarray, labels: dict[int, str]) -> Figure:
    fig = Figure(figsize=(5 * len(labels), 4))
    axes = fig.subplots(1, len(labels), sharey=True)
    y = np.asarray(y_true)
    bins = np.linspace(0, 1, 41)
    for ax, (c, name) in zip(axes, labels.items()):
        for t, true_name in labels.items():
            ax.hist(proba[y == t, c], bins=bins, density=True, histtype="step", lw=1.5, label=f"true {true_name}")
        ax.set(title=f"P({name})", xlabel="predicted probability")
    axes[0].set_ylabel("density")
    axes[-1].legend()
    fig.suptitle("Test months: predicted probabilities by true class")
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


# Used to see which features the trees rely on. Gain = average loss reduction of the splits on the feature
def feature_importance(model, encoded_names: np.ndarray) -> Figure:
    # "numeric__Distance" -> Distance; "categorical__Origin_2" (Origin, target-encoded for class 2) -> Origin
    names = [n.split("__", 1)[1] for n in encoded_names]
    names = [n.rsplit("_", 1)[0] if e.startswith("categorical__") else n for n, e in zip(names, encoded_names)]
    gain = pd.Series(model.feature_importances_, index=names).groupby(level=0).sum().sort_values()
    fig = Figure(figsize=(7, 0.35 * len(gain) + 1.2))
    ax = fig.subplots()
    ax.barh(gain.index, gain.to_numpy())
    ax.set(xlabel="share of the total gain", title="Feature importance (gain)")
    fig.tight_layout()
    return fig
