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

    def plot_confusion_matrix(self, ax=None, normalize: bool = True):
        """Heat map of the confusion matrix"""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(9, 8))
        C = self.confusion_matrix(normalize)
        # idk if we will use this
        if True:
            counts = self.confusion_matrix(normalize=False)
            for i in self.labels:
                for j in self.labels:
                    if counts[i, j] == 0:
                        continue
                    if C[i, j] > 0.5:
                        color = "white"
                    else:
                        color = "black"
                    ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=7, color=color)
        im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(self.labels, self.class_names, rotation=90, fontsize=12)
        ax.set_yticks(self.labels, self.class_names, fontsize=12)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.figure.colorbar(im, ax=ax)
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
    where only one of the two is right"""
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
    im = ax.imshow(values.values, cmap="viridis", vmin=vmin, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(values.columns)), values.columns, rotation=90)
    names = []
    for c in values.index:
        names.append(f"{c} ({support[c]})")
    ax.set_yticks(range(len(values.index)), names)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values.values[i, j]
            color = "black" if (v - vmin) / (1 - vmin) > 0.6 else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.colorbar(im, ax=ax, label=label)
    return ax




class HyperparameterSearch:
    def __init__(self, build, grid: dict[str, list], score: str = "macro_f1", seed: int = 2026):
        self.build = build
        self.grid = grid
        self.score = score
        self.seed = seed
        self.results: list[dict] = []
        self.best_params: dict | None = None
        self.best_model = None

    @staticmethod
    def _norm(v) -> str:
        """One string per hyperparameter value, the same before and after a csv round trip
        (20 and 20.0 -> '20.0', None and NaN -> 'None', (128,) and '(128,)' -> '(128,)')."""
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

    def best_from_csv(self, csv_path) -> dict:
        """the best grid point of a finished search, without fitting anything"""
        rows = pd.read_csv(csv_path)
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
        """
        y_val = val.y.numpy()
        if self.score == "log_loss":
            sign = -1
        else:
            sign = 1

        keys = list(self.grid)
        key = []
        for k in keys:
            key.append(self.grid[k])
        combos = list(itertools.product(*key))
        self.results, best = [], -np.inf
        self.best_params, self.best_model = None, None

        def combo_key(row: dict) -> tuple:
            # a column missing in an old csv never matches a new combination
            return tuple(self._norm(row[k]) if k in row else "<missing>" for k in keys)

        # earlier runs
        if csv_path is not None and Path(csv_path).exists():
            self.results = pd.read_csv(csv_path).to_dict("records")
            for row in self.results:
                if sign * row[self.score] > best:
                    best = sign * row[self.score]
                    self.best_params = self._grid_values(row)
            print(f"{csv_path}: {len(self.results)} earlier runs, best {self.score} = {sign * best:.3}")
        done = {combo_key(row) for row in self.results}

        for i, values in enumerate(combos, start=1):
            params = dict(zip(keys, values))
            if combo_key(params) in done:
                print(f"[{i}/{len(combos)}] {params} already in {csv_path}, skipped")
                continue
            set_seed(self.seed)
            model = self.build(params)
            model.fit(train, val)
            summary = Metrics(y_val, model.predict_proba(val)).summary()

            row = {**params, **summary, "n_params": model.n_params()}
            trainer = getattr(model, "trainer", None)
            if trainer is not None:
                row["best_epoch"] = trainer.best_epoch
            self.results.append(row)
            done.add(combo_key(params))

            print(f"[{i}/{len(combos)}] {params} {self.score} = {summary[self.score]:.3}")

            if sign * summary[self.score] > best:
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



if __name__ == "__main__":
    from dataclasses import replace
    from code.config import Config, set_seed
    from code.GravitySpyLoader import GravitySpyData, build_datasets, class_weights
    from code.classifier import TorchClassifier, Trainer
    from code.Networks import LogisticRegressionNet
    import itertools

    config = Config(views=("1.0",), pool=4, epochs=20)
    set_seed(config.seed)
    data = GravitySpyData(config)
    data.load()
    train, val, test = build_datasets(data, flat=True, pool=config.pool)
    w = class_weights(train.y.numpy())

    def build(params):
        cfg11 = replace(config, **params)
        return TorchClassifier(LogisticRegressionNet(train.x.shape[1]), Trainer(cfg11, class_weights=w), name=f"LR {params}")

    search = HyperparameterSearch(build, {"lr": [1e-3, 1e-2], "weight_decay": [0.0, 1e-3]})
    best = search.run(train, val)
    print("best:", best)

    # One line per combination
    for row in search.results:
        print(f"lr={row['lr']:.3} wd={row['weight_decay']:.3}, macro-F1={row['macro_f1']:.3}  balanced acc={row['balanced_accuracy']:.3}, best epoch={row['best_epoch']}")

    m = Metrics(val.y.numpy(), search.best_model.predict_proba(val), data.classes)
    acc, se = m.accuracy()
    print(f"\naccuracy {acc:.3} +- {se:.3}")
    print(f"balanced accuracy {m.balanced_accuracy():.3}")
    print(f"macro-F1 {m.macro_f1():.3}")
    print(m.per_class_report().round(3))

"""
# this worked very well
❯ python3 evaluation.py
epoch 1: train loss 1.7, val loss 1.09, val acc 0.842
epoch 2: train loss 0.861, val loss 0.836, val acc 0.824
epoch 3: train loss 0.601, val loss 0.731, val acc 0.883
epoch 4: train loss 0.489, val loss 0.69, val acc 0.878
epoch 5: train loss 0.396, val loss 0.65, val acc 0.877
epoch 6: train loss 0.342, val loss 0.632, val acc 0.891
epoch 7: train loss 0.296, val loss 0.618, val acc 0.882
epoch 8: train loss 0.257, val loss 0.605, val acc 0.902
epoch 9: train loss 0.231, val loss 0.622, val acc 0.9
epoch 10: train loss 0.208, val loss 0.593, val acc 0.9
epoch 11: train loss 0.188, val loss 0.607, val acc 0.905
epoch 12: train loss 0.17, val loss 0.62, val acc 0.887
epoch 13: train loss 0.158, val loss 0.601, val acc 0.906
epoch 14: train loss 0.154, val loss 0.619, val acc 0.906
epoch 15: train loss 0.137, val loss 0.605, val acc 0.908
epoch 16: train loss 0.135, val loss 0.644, val acc 0.904
epoch 17: train loss 0.123, val loss 0.616, val acc 0.906
epoch 18: train loss 0.116, val loss 0.613, val acc 0.909
epoch 19: train loss 0.105, val loss 0.628, val acc 0.907
epoch 20: train loss 0.1, val loss 0.622, val acc 0.906
[1/4] {'lr': 0.001, 'weight_decay': 0.0}  macro_f1 = 0.856)
epoch 1: train loss 1.7, val loss 1.09, val acc 0.842
epoch 2: train loss 0.863, val loss 0.838, val acc 0.826
epoch 3: train loss 0.604, val loss 0.733, val acc 0.885
epoch 4: train loss 0.493, val loss 0.691, val acc 0.877
epoch 5: train loss 0.401, val loss 0.651, val acc 0.877
epoch 6: train loss 0.349, val loss 0.632, val acc 0.891
epoch 7: train loss 0.303, val loss 0.619, val acc 0.881
epoch 8: train loss 0.266, val loss 0.604, val acc 0.901
epoch 9: train loss 0.24, val loss 0.619, val acc 0.9
epoch 10: train loss 0.219, val loss 0.589, val acc 0.896
epoch 11: train loss 0.2, val loss 0.601, val acc 0.903
epoch 12: train loss 0.182, val loss 0.614, val acc 0.883
epoch 13: train loss 0.171, val loss 0.592, val acc 0.903
epoch 14: train loss 0.166, val loss 0.611, val acc 0.905
epoch 15: train loss 0.152, val loss 0.593, val acc 0.909
epoch 16: train loss 0.149, val loss 0.617, val acc 0.902
epoch 17: train loss 0.138, val loss 0.6, val acc 0.906
epoch 18: train loss 0.14, val loss 0.593, val acc 0.905
epoch 19: train loss 0.124, val loss 0.604, val acc 0.91
epoch 20: train loss 0.119, val loss 0.598, val acc 0.904
[2/4] {'lr': 0.001, 'weight_decay': 0.001}  macro_f1 = 0.85)
epoch 1: train loss 1.66, val loss 0.954, val acc 0.827
epoch 2: train loss 0.71, val loss 0.972, val acc 0.845
epoch 3: train loss 0.362, val loss 1.04, val acc 0.872
epoch 4: train loss 0.241, val loss 1.05, val acc 0.856
epoch 5: train loss 0.264, val loss 1.12, val acc 0.86
epoch 6: train loss 0.257, val loss 1.0, val acc 0.892
epoch 7: train loss 0.169, val loss 1.14, val acc 0.869
epoch 8: train loss 0.122, val loss 1.29, val acc 0.87
epoch 9: train loss 0.192, val loss 1.3, val acc 0.869
epoch 10: train loss 0.331, val loss 1.53, val acc 0.843
epoch 11: train loss 0.259, val loss 1.22, val acc 0.847
epoch 12: train loss 0.143, val loss 1.35, val acc 0.884
epoch 13: train loss 0.101, val loss 1.29, val acc 0.889
epoch 14: train loss 0.104, val loss 1.53, val acc 0.868
epoch 15: train loss 0.207, val loss 1.65, val acc 0.874
epoch 16: train loss 0.164, val loss 1.53, val acc 0.885
epoch 17: train loss 0.128, val loss 1.6, val acc 0.865
epoch 18: train loss 0.302, val loss 1.7, val acc 0.868
epoch 19: train loss 0.146, val loss 1.51, val acc 0.885
epoch 20: train loss 0.0724, val loss 1.73, val acc 0.871
[3/4] {'lr': 0.01, 'weight_decay': 0.0}  macro_f1 = 0.732)
epoch 1: train loss 1.65, val loss 0.93, val acc 0.826
epoch 2: train loss 0.655, val loss 1.04, val acc 0.824
epoch 3: train loss 0.332, val loss 1.01, val acc 0.861
epoch 4: train loss 0.288, val loss 1.08, val acc 0.868
epoch 5: train loss 0.298, val loss 0.971, val acc 0.831
epoch 6: train loss 0.26, val loss 0.852, val acc 0.89
epoch 7: train loss 0.268, val loss 0.807, val acc 0.882
epoch 8: train loss 0.186, val loss 0.872, val acc 0.877
epoch 9: train loss 0.214, val loss 0.911, val acc 0.875
epoch 10: train loss 0.256, val loss 1.14, val acc 0.828
epoch 11: train loss 0.243, val loss 0.942, val acc 0.831
epoch 12: train loss 0.209, val loss 0.886, val acc 0.879
epoch 13: train loss 0.203, val loss 1.1, val acc 0.849
epoch 14: train loss 0.3, val loss 1.31, val acc 0.855
epoch 15: train loss 0.241, val loss 1.08, val acc 0.871
epoch 16: train loss 0.363, val loss 1.35, val acc 0.858
epoch 17: train loss 0.283, val loss 1.32, val acc 0.829
epoch 18: train loss 0.189, val loss 1.09, val acc 0.87
epoch 19: train loss 0.209, val loss 1.06, val acc 0.874
epoch 20: train loss 0.192, val loss 1.36, val acc 0.849
[4/4] {'lr': 0.01, 'weight_decay': 0.001}  macro_f1 = 0.818)
best: None
lr=0.001 wd=0.0, macro-F1=0.856  balanced acc=0.862, best epoch=10
lr=0.001 wd=0.001, macro-F1=0.85  balanced acc=0.859, best epoch=10
lr=0.01 wd=0.0, macro-F1=0.732  balanced acc=0.74, best epoch=1
lr=0.01 wd=0.001, macro-F1=0.818  balanced acc=0.839, best epoch=7

accuracy 0.900 +- 0.009
balanced accuracy 0.862
macro-F1 0.856
                     precision  recall     f1  support
1080Lines                0.904   0.959  0.931       49
1400Ripples              0.650   1.000  0.788       13
Air_Compressor           1.000   0.875  0.933        8
Blip                     0.961   0.905  0.932      274
Chirp                    1.000   0.889  0.941        9
Extremely_Loud           0.976   0.872  0.921       47
Helix                    0.977   1.000  0.988       42
Koi_Fish                 0.936   0.972  0.954      106
Light_Modulation         0.971   0.932  0.951       73
Low_Frequency_Burst      0.951   0.819  0.880       94
Low_Frequency_Lines      0.779   0.803  0.791       66
No_Glitch                0.487   0.950  0.644       20
None_of_the_Above        0.636   0.538  0.583       13
Paired_Doves             1.000   0.667  0.800        3
Power_Line               0.985   1.000  0.993       67
Repeating_Blips          0.536   0.750  0.625       40
Scattered_Light          0.985   0.971  0.978       68
Scratchy                 0.960   0.960  0.960       50
Tomte                    0.773   1.000  0.872       17
Violin_Mode              0.952   0.938  0.945       64
Wandering_Line           1.000   0.500  0.667        6
Whistle                  0.886   0.674  0.765       46
"""








# we remake this func so we dont lookse our test setutp (im not that good with  looking back with git)
# if __name__ == "__main__":
#     from config import Config, set_seed
#     from GravitySpyLoader import GravitySpyData, build_datasets, class_weights
#     from classifier import TorchClassifier, Trainer
#     from Networks import LogisticRegressionNet

#     config = Config(views=("1.0",), pool=4, epochs=20, lr=1e-3, weight_decay=0.0)
#     set_seed(config.seed)
#     data = GravitySpyData(config)
#     data.load()
#     train, val, test = build_datasets(data, flat=True, pool=config.pool)
#     w = class_weights(train.y.numpy())
#     y_va = val.y.numpy()

#     model = TorchClassifier(LogisticRegressionNet(train.x.shape[1]), Trainer(config, class_weights=w), name="LR")
#     model.fit(train, val)

#     m = Metrics(y_va, model.predict_proba(val), data.classes)
#     #print(m.summary())
#     print(m.per_class_report().round(3))


"""
❯ python3 evaluation.py
epoch 1: train loss 1.7, val loss 1.09, val acc 0.842
epoch 2: train loss 0.861, val loss 0.836, val acc 0.824
epoch 3: train loss 0.601, val loss 0.731, val acc 0.883
epoch 4: train loss 0.489, val loss 0.69, val acc 0.878
epoch 5: train loss 0.396, val loss 0.65, val acc 0.877
epoch 6: train loss 0.342, val loss 0.632, val acc 0.891
epoch 7: train loss 0.296, val loss 0.618, val acc 0.882
epoch 8: train loss 0.257, val loss 0.605, val acc 0.902
epoch 9: train loss 0.231, val loss 0.622, val acc 0.9
epoch 10: train loss 0.208, val loss 0.593, val acc 0.9
epoch 11: train loss 0.188, val loss 0.607, val acc 0.905
epoch 12: train loss 0.17, val loss 0.62, val acc 0.887
epoch 13: train loss 0.158, val loss 0.601, val acc 0.906
epoch 14: train loss 0.154, val loss 0.619, val acc 0.906
epoch 15: train loss 0.137, val loss 0.605, val acc 0.908
epoch 16: train loss 0.135, val loss 0.644, val acc 0.904
epoch 17: train loss 0.123, val loss 0.616, val acc 0.906
epoch 18: train loss 0.116, val loss 0.613, val acc 0.909
epoch 19: train loss 0.105, val loss 0.628, val acc 0.907
epoch 20: train loss 0.1, val loss 0.622, val acc 0.906
                     precision  recall     f1  support
1080Lines                0.904   0.959  0.931       49
1400Ripples              0.650   1.000  0.788       13
Air_Compressor           1.000   0.875  0.933        8
Blip                     0.961   0.905  0.932      274
Chirp                    1.000   0.889  0.941        9
Extremely_Loud           0.976   0.872  0.921       47
Helix                    0.977   1.000  0.988       42
Koi_Fish                 0.936   0.972  0.954      106
Light_Modulation         0.971   0.932  0.951       73
Low_Frequency_Burst      0.951   0.819  0.880       94
Low_Frequency_Lines      0.779   0.803  0.791       66
No_Glitch                0.487   0.950  0.644       20
None_of_the_Above        0.636   0.538  0.583       13
Paired_Doves             1.000   0.667  0.800        3
Power_Line               0.985   1.000  0.993       67
Repeating_Blips          0.536   0.750  0.625       40
Scattered_Light          0.985   0.971  0.978       68
Scratchy                 0.960   0.960  0.960       50
Tomte                    0.773   1.000  0.872       17
Violin_Mode              0.952   0.938  0.945       64
Wandering_Line           1.000   0.500  0.667        6
Whistle                  0.886   0.674  0.765       46
"""