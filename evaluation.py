import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score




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

# for most of these there exist packs t ouse


def summary(self):
        # returns a print of all or the relevant metrics in one in one callable, for simplicity
    return ...




# whatever hyperparameter search should prob be in here aswell







if __name__ == "__main__":
    from config import Config, set_seed
    from GravitySpyLoader import GravitySpyData, build_datasets, class_weights
    from classifier import TorchClassifier, Trainer
    from Networks import LogisticRegressionNet

    config = Config(views=("1.0",), pool=4, epochs=20, lr=1e-3, weight_decay=0.0)
    set_seed(config.seed)
    data = GravitySpyData(config)
    data.load()
    train, val, test = build_datasets(data, flat=True, pool=config.pool)
    w = class_weights(train.y.numpy())
    y_va = val.y.numpy()

    model = TorchClassifier(LogisticRegressionNet(train.x.shape[1]), Trainer(config, class_weights=w), name="LR")
    model.fit(train, val)

    m = Metrics(y_va, model.predict_proba(val), data.classes)
    #print(m.summary())
    print(m.per_class_report().round(3))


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