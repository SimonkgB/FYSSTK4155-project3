import numpy as np
import pandas as pd
import itertools
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score
import os
import joblib
from pathlib import Path

from config import set_seed
from plot_style import legend_style
from GravitySpyLoader import GlitchDataset
from classifier import TorchClassifier


class Metrics:
    """Class which will contain all (or most) measures of a model for a split"""
    def __init__(self, y_true: np.ndarray, proba: np.ndarray, class_names: list[str] | None = None):
        self.y_true = np.asarray(y_true)
        self.proba = np.asarray(proba)
        self.y_pred = self.proba.argmax(axis=1)
        self.n_classes = self.proba.shape[1]
        self.labels = np.arange(self.n_classes)
        self.class_names = class_names or [str(k) for k in self.labels]

    def accuracy(self) -> tuple[float, float]:
        """accuracy, standard error"""
        n = len(self.y_true)
        p = float((self.y_pred == self.y_true).mean())
        return p, float(np.sqrt(p *(1 - p) / n))

    def balanced_accuracy(self) -> float:
        """Mean recall over the classes present in y_true: every class counts equally."""
        C = self.confusion_matrix(normalize=False)
        support = C.sum(axis=1)
        present = support > 0
        return float(np.mean(np.diag(C)[present] / support[present]))

    def macro_f1(self) -> float:
        """Unweighted mean of the per-class F1 scores"""
        return float(f1_score(self.y_true, self.y_pred, labels=self.labels, average="macro", zero_division=0))

    def confusion_matrix(self, normalize: bool = True) -> np.ndarray:
        if normalize:
            norm = "true"
        else:
            norm = None
        return confusion_matrix(self.y_true, self.y_pred, labels=self.labels, normalize=norm)

    def per_class_report(self) -> pd.DataFrame:
        """precision, recall, F1, support per class."""
        p, r, f, s = precision_recall_fscore_support(self.y_true, self.y_pred, labels=self.labels, zero_division=0)
        return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=self.class_names)

    def roc_auc(self) -> dict[str, float]:
        """One-vs-rest AUC per class, plus macro average"""
        auc = {}
        for k, name in zip(self.labels, self.class_names):
            is_k = self.y_true == k
            if is_k.any() and not is_k.all():
                auc[name] = float(roc_auc_score(is_k, self.proba[:, k]))
            else:
                auc[name] = float("nan")
        auc["macro"] = float(np.nanmean(list(auc.values())))
        return auc

    def log_loss(self) -> float:
        """Mean cross entropy"""
        p = np.clip(self.proba, 1e-12, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        return float(log_loss(self.y_true, p, labels=self.labels))

    def summary(self) -> dict[str, float]:
        """The headline numbers for the comparison talbe"""
        acc, se = self.accuracy()
        return {"accuracy": acc, "accuracy_se": se, "balanced_accuracy": self.balanced_accuracy(),
                        "macro_f1": self.macro_f1(), "roc_auc_macro": self.roc_auc()["macro"], "log_loss": self.log_loss()}


    def plot_confusion_matrix(self, ax=None):
        """Heat map of the confusion matrix
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
        for: asked if a command to adjust axis labels position, got: set_horizontalalignment
        """
        import matplotlib.pyplot as plt
        import matplotlib.patheffects as pe
        import numpy as np

        if ax is None:
            _, ax = plt.subplots(figsize=(9, 8))

        counts = self.confusion_matrix(normalize=False).astype(float)
        off_diagonal = counts[~np.eye(counts.shape[0], dtype=bool)]
        threshold = 0.5 * off_diagonal.max()

        for i in self.labels:
            for j in self.labels:
                count = int(counts[i, j])
                if count == 0:
                    continue

                if i == j:
                    color = "black"
                elif count > threshold:
                    color = "white"
                else:
                    color = "black"

                ax.text(
                    j, i, count,
                    ha="center", va="center",
                    color=color,
                    fontsize=14,
                    path_effects=[
                        pe.withStroke(linewidth=1, foreground=color)])

        np.fill_diagonal(counts, np.nan)

        cmap = plt.colormaps["YlGnBu"].copy()
        cmap.set_bad("white")

        im = ax.imshow(counts, cmap=cmap)

        ax.grid(False)
        ax.set_xticks(np.arange(len(self.labels) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(self.labels) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=1)
        ax.tick_params(which="minor", bottom=False, left=False)

        class_names = [name.replace("_", " ") for name in self.class_names]
        ax.set_xticks(self.labels, class_names, rotation=90, fontsize=14)
        ax.set_yticks(self.labels, class_names, fontsize=14)


        ax.set_xlabel("Predicted class", rotation=90, fontsize=16)
        ax.set_ylabel("True class", rotation=0, fontsize = 16)

        ax.xaxis.set_label_coords(-0.01, -0.04)
        #ax.yaxis.set_label_coords(-0.255, -0.035)  # bot
        ax.yaxis.set_label_coords(-0.255, 1)    # top

        ax.xaxis.label.set_horizontalalignment("right")
        ax.yaxis.label.set_horizontalalignment("left")
        # Colorbar: move closer to the plot
        cbar = ax.figure.colorbar(
            im,
            ax=ax,
            pad=0.01,
            fraction=0.046)

        return ax


    def plot_roc(self, ax=None, per_class: bool = True, label: str = ""):
        """ Plot both one v all or several models in one plot."""
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 6))
        if per_class:
            auc = self.roc_auc()
            for k, name in zip(self.labels, self.class_names):
                is_k = self.y_true == k
                if not is_k.any():
                    continue
                fpr, tpr, _ = roc_curve(is_k, self.proba[:, k])
                linestyle = ["-", "--", ":", "-."][k // 7]
                ax.plot(fpr, tpr, lw=1, linestyle=linestyle, label=f"{name} ({auc[name]:.3f})")
        else:
            onehot = np.eye(self.n_classes)[self.y_true]
            fpr, tpr, _ = roc_curve(onehot.ravel(), self.proba.ravel())
            auc = roc_auc_score(onehot.ravel(), self.proba.ravel())
            ax.plot(fpr, tpr, label=f"{label} (micro AUC {auc:.3f})")
        chance = np.logspace(-4, 0, 100)
        ax.plot(chance, chance, "k:", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
        ax.set_xlabel("false positive rate")
        ax.set_ylabel("true positive rate")
        ax.legend(fontsize=6, ncol=2, **legend_style)
        return ax

    def reliability(self, bins: np.ndarray, min_count: int = 10) -> tuple[list, list]:
        """mean confidence (largest predicted probability) and fraction correct per confidence bin
        """
        conf = self.proba.max(axis=1)
        correct = self.y_pred == self.y_true
        which = np.digitize(conf, bins[1:-1])
        x, frac = [], []
        for b in range(len(bins) - 1):
            if (which == b).sum() >= min_count:
                x.append(conf[which == b].mean())
                frac.append(correct[which == b].mean())
        return x, frac


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """mean recall over the classes present in y
    this is same as Metrics.balanced_accuracy, from labels only"""
    recalls = []
    for k in np.unique(y):
        recalls.append(np.mean(pred[y == k] == k))
    return np.mean(recalls)


def paired_bootstrap(y: np.ndarray, preds: dict[str, np.ndarray], n: int = 1000, seed: int = 2026) -> dict[str, pd.DataFrame]:
    """macro-F1 and balanced accuracy of every model on n resamples of the test set, the same resamples
    for all models so differences between models are paired. One DataFrame (resample x model) per score"""
    rng = np.random.default_rng(seed)
    boot = {"macro_f1": {}, "balanced_accuracy": {}}
    for score in boot:
        for name in preds:
            boot[score][name] = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        y_b = y[idx]
        present = np.unique(y_b)   # a rare class can drop out of a resample, only score the classes present
        for name, pred in preds.items():
            p_b = pred[idx]
            boot["macro_f1"][name].append(f1_score(y_b, p_b, labels=present, average="macro", zero_division=0))
            boot["balanced_accuracy"][name].append(balanced_accuracy(y_b, p_b))
    return {score: pd.DataFrame(values) for score, values in boot.items()}


def bootstrap_intervals(samples: pd.DataFrame, point: pd.Series, ref: str) -> pd.DataFrame:
    """95 % percentile intervals of a score, and of its paired difference to the reference model"""
    diff = samples.sub(samples[ref], axis=0)
    return pd.DataFrame({point.name: point, "lo": samples.quantile(0.025), "hi": samples.quantile(0.975),
                         "diff": point - point[ref],
                         "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975)})


def mcnemar(y: np.ndarray, preds: dict[str, np.ndarray], against: list[str]) -> pd.DataFrame:
    """McNemar test of every model against each model in against an exact binomial test on the samples
    where only one of the two is right
    AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
    for: finding scipy's binomtest for the exact test
    """
    from scipy.stats import binomtest
    rows = []
    for other in against:
        right_other = preds[other] == y
        for name, pred in preds.items():
            if name == other:
                continue
            right = pred == y
            only_model = int((right & ~right_other).sum())
            only_other = int((~right & right_other).sum())
            p = binomtest(only_model, only_model + only_other).pvalue
            rows.append({"model": name, "against": other, "only_model_right": only_model,
                         "only_other_right": only_other, "p_value": p})
    return pd.DataFrame(rows)


def plot_class_heatmap(values: pd.DataFrame, support: pd.Series, label: str, vmin: float):
    """per-class score of every model, the classes labelled with their support"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(values.values, cmap="YlGnBu", vmin=vmin, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(values.columns)), values.columns, rotation=90)
    names = []
    for c in values.index:
        names.append(f"{c} ({support[c]})")
    ax.set_yticks(range(len(values.index)), names)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values.values[i, j]
            # text colour from the relative luminance of the cell colour itself, so it holds for any colour map
            r, g, b, _ = im.cmap(im.norm(v))
            color = "black" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.45 else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, label=label)
    return ax




class HyperparameterSearch:
    def __init__(self, build, grid: dict[str, list] | list[dict[str, list]], score: str = "macro_f1", seed: int = 2026):
        """grid: one grid, or a list of grids that are searched together (every grid has the same keys).
        The model is selected among the points of the first grid only, the later grids are fitted and
        recorded but do not change the selection"""
        self.build = build
        self.grids = grid if isinstance(grid, list) else [grid]
        self.grid = {}   # every value a key takes in any of the grids
        for g in self.grids:
            for k, values in g.items():
                if k not in self.grid:
                    self.grid[k] = []
                for v in values:
                    if v not in self.grid[k]:
                        self.grid[k].append(v)
        self.first = {self._key(c) for c in self._combos(self.grids[0])}   # the points the model is selected from
        self.score = score
        self.seed = seed
        self.results: list[dict] = []
        self.best_params: dict | None = None
        self.best_model = None

    @staticmethod
    def _norm(v) -> str:
        """One string per hyperparameter value, the same before and after a csv round trip
        (20 and 20.0 -> '20.0', None and NaN -> 'None', (128,) and '(128,)' -> '(128,)').
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
        for: why resumed searches re-ran finished grid points (csv reads ints as floats, None as NaN)
        """
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "None"
        try:
            return repr(float(v))
        except (TypeError, ValueError):
            return str(v)

    def _grid_values(self, row: dict) -> dict:
        """the hyperparameters of a csv row as the grid's own values (a tuple, not the csv text '(128,)')"""
        params = {}
        for k in self.grid:
            params[k] = row.get(k)
            for v in self.grid[k]:
                if k in row and self._norm(v) == self._norm(row[k]):
                    params[k] = v
        return params

    @staticmethod
    def _combos(grid: dict) -> list[dict]:
        return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]

    def _key(self, row: dict) -> tuple:
        return tuple(self._norm(row[k]) for k in self.grid)

    def _selectable(self, row: dict) -> bool:
        """True if the row is a point of the first grid, the one the model is selected from"""
        return self._key(row) in self.first

    def best_from_csv(self, csv_path) -> dict:
        """the best grid point of a finished search, without fitting anything"""
        rows = pd.read_csv(csv_path)
        rows = rows[[self._selectable(r) for r in rows.to_dict("records")]]
        if self.score == "log_loss":
            best = rows.loc[rows[self.score].idxmin()]
        else:
            best = rows.loc[rows[self.score].idxmax()]
        return self._grid_values(best.to_dict())

    def run(self, train: GlitchDataset, val: GlitchDataset, csv_path=None, model_path=None) -> dict:
        """Fit every combination, record score and training time. then returns the best
        # AI used: GPT-OSS120B on UiO GPT
        # for what: when defining row, it proposed using the double asterisk operator for both
        #   params and summary to pass all arguments
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
        for: os.replace via a .tmp file, so a killed job doesnt leave half a csv
        """
        y_val = val.y.numpy()
        if self.score == "log_loss":
            sign = -1
        else:
            sign = 1

        combos, seen = [], set()   # the points of every grid, each once
        for g in self.grids:
            for params in self._combos(g):
                if self._key(params) not in seen:
                    seen.add(self._key(params))
                    combos.append(params)
        self.results, best = [], -np.inf
        self.best_params, self.best_model = None, None

        # earlier runs
        if csv_path is not None and Path(csv_path).exists():
            self.results = pd.read_csv(csv_path).to_dict("records")
            for row in self.results:
                if self._selectable(row) and sign * row[self.score] > best:
                    best = sign * row[self.score]
                    self.best_params = self._grid_values(row)
            print(f"{csv_path}: {len(self.results)} earlier runs, best {self.score} = {sign * best:.3}")
        done = {self._key(row) for row in self.results}

        for i, params in enumerate(combos, start=1):
            if self._key(params) in done:
                print(f"[{i}/{len(combos)}] {params} already in {csv_path}, skipped")
                continue
            set_seed(self.seed)
            model = self.build(params)
            model.fit(train, val)
            summary = Metrics(y_val, model.predict_proba(val)).summary()

            row = {**params, **summary, "n_params": model.n_params()}
            if isinstance(model, TorchClassifier):   # the trees have no epochs
                row["best_epoch"] = model.trainer.best_epoch
                row["epochs"] = model.trainer.config.epochs   # the epoch limit, to mark fits that never stopped early
            self.results.append(row)
            done.add(self._key(params))

            print(f"[{i}/{len(combos)}] {params} {self.score} = {summary[self.score]:.3}")

            if self._selectable(params) and sign * summary[self.score] > best:
                best, self.best_params, self.best_model = sign * summary[self.score], params, model
                if model_path is not None:
                    joblib.dump(model, model_path)

            if csv_path is not None:
                # write to a temporary file first so a killed job never leaves half a csv
                tmp = f"{csv_path}.tmp"
                pd.DataFrame(self.results).to_csv(tmp, index=False)
                os.replace(tmp, csv_path)

        # the best run was done in an earlier job: use the model saved then
        if self.best_model is None and model_path is not None and Path(model_path).exists():
            self.best_model = joblib.load(model_path)
        return self.best_params

    def plot_heatmap(self, row: str, col: str, fixed: dict | None = None, ax=None):
        """Heat map of the validation score over two hyperparameters."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))
        df = pd.DataFrame(self.results)
        # compare as strings, since tuples and None come back from the csv as text
        for k in [row, col, *(fixed or {})]:
            df[k] = df[k].fillna("None").astype(str)
        for k, v in (fixed or {}).items():
            df = df[df[k] == str(v)]
        table = df.pivot_table(index=row, columns=col, values=self.score, aggfunc="max")
        im = ax.imshow(table.values, cmap="viridis")
        ax.grid(False)
        ax.set_xticks(range(len(table.columns)), table.columns)
        ax.set_yticks(range(len(table.index)), table.index)
        ax.set_xlabel(col)
        ax.set_ylabel(row)
        for i in range(len(table.index)):
            for j in range(len(table.columns)):
                ax.text(j, i, f"{table.values[i, j]:.3f}", ha="center", va="center", color="white")
        ax.figure.colorbar(im, ax=ax, label=f"validation {self.score.replace('_', '-')}")
        return ax
