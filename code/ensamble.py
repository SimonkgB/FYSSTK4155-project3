import numpy as np
from GravitySpyLoader import GlitchDataset
from config import N_CLASSES
from sklearn.linear_model import LogisticRegression


"""
i have not defined the type of all variables (as i have been trying to do throught this project), due
to limited time on my side, ill add them once im done, with all the code, or auto annotate script
magiclly starts working again xd
"""



def member_data(data: GlitchDataset, view) -> GlitchDataset:
    if view is None:
        return data
    return GlitchDataset(data.x[:, view:view + 1], data.y)

class SoftVoting():
    """Average of the predicted probabilities of several classifiers"""
    def __init__(self, members, weights = None, views = None):
        self.members = members
        if weights is None:
            weights = [1.0] * len(members)
        self.weights = np.asarray(weights, dtype=float) / np.sum(weights)
        self.views: list[int | None] = [None] * len(members)
        if views is not None:
            self.views = list(views)
        self.name = "soft_voting"

    def member_probas(self, data: GlitchDataset) -> list[np.ndarray]:
        """One (N, n_classes) probability array per member"""
        probas = []
        for member, view in zip(self.members, self.views):
            probas.append(member.predict_proba(member_data(data, view)))
        return probas

    def predict_proba(self, data):
        probas = self.member_probas(data)
        out = np.zeros_like(probas[0])
        for w, p in zip(self.weights, probas):
            out += w * p
        return out

    def n_params(self):
        total = 0
        for member in self.members:
            total += member.n_params()
        return total

    def error_correlation(self, data: GlitchDataset) -> np.ndarray:
        """Pairwise correlation of the members"""
        # rho close to 1: members make the same mistakes, averaging gains little.
        # rho close to 0: errors are independent, averaging reduces the variance most
        y = data.y.numpy()
        errors = []
        for p in self.member_probas(data):
            wrong = (p.argmax(axis=1) != y).astype(float)
            errors.append(wrong)
        return np.corrcoef(np.stack(errors))



class Stacking():
    def __init__(self, members, views):
        self.members = members
        meta_model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000) # we could change this, but i belive this is quite optimal already
        self.meta_model = meta_model
        self.views = [None] * len(members)
        if views is not None:
            self.views = list(views)
        self.name = "stacking"

    def meta_features(self, data: GlitchDataset):
        feats = []
        for member, view in zip(self.members, self.views):
            p = member.predict_proba(member_data(data, view))
            feats.append(np.log(np.clip(p, 1e-7, 1.0)))
        return np.concatenate(feats, axis=1)

    def fit(self, _train , val):
        """Fit the meta-model on meta_features(val)"""
        self.meta_model.fit(self.meta_features(val), val.y.numpy())
        return self

    def predict_proba(self, data):
        Z = self.meta_features(data)
        p = self.meta_model.predict_proba(Z)
        out = np.zeros((len(Z), N_CLASSES))
        out[:, self.meta_model.classes_] = p
        return out

    def cv_predict_proba(self, val: GlitchDataset, k: int = 5, seed: int = 2026):
        """
        AI used: UiO GPT: Qwen 3.8 (alibaba)
        For: Finding the premade cross-validation function in sklearn
        """
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        Z = self.meta_features(val)
        y = val.y.numpy()
        folds = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        p = cross_val_predict(clone(self.meta_model), Z, y, cv=folds, method="predict_proba")
        out = np.zeros((len(Z), N_CLASSES))
        out[:, np.unique(y)] = p
        return out

    def n_params(self):
        meta = self.meta_model
        total = int(np.size(meta.coef_) + np.size(meta.intercept_))
        for member in self.members:
            total += member.n_params()
        return total









if __name__ == "__main__":
    from code.config import Config, DURATIONS, set_seed
    from code.GravitySpyLoader import GravitySpyData, build_datasets, class_weights
    from code.classifier import TorchClassifier, Trainer
    from code.Networks import CNN
    from code.evaluation import Metrics

    config = Config(views=DURATIONS, epochs=10, lr=1e-3, weight_decay=1e-4)
    set_seed(config.seed)
    data = GravitySpyData(config)
    data.load()
    train, val, test = build_datasets(data, flat=False)
    w = class_weights(train.y.numpy())
    y_va = val.y.numpy()

    members = []
    views = [0, 1, 2, 3]
    for v in views:
        set_seed(config.seed)
        model = TorchClassifier(CNN(in_channels=1), Trainer(config, class_weights=w), name=f"CNN {DURATIONS[v]} s")
        model.fit(member_data(train, v), member_data(val, v))
        members.append(model)
        m = Metrics(y_va, model.predict_proba(member_data(val, v)))
        print(f"{model.name}: macro-F1 {m.macro_f1():.3}, balanced acc {m.balanced_accuracy():.3}")

    vote = SoftVoting(members, views=views)
    m = Metrics(y_va, vote.predict_proba(val))
    print(f"soft voting: macro-F1 {m.macro_f1():.3}, balanced acc {m.balanced_accuracy():.3}")
    print("error correlation between windows\n", vote.error_correlation(val))

    stack = Stacking(members, views=views).fit(train, val)
    m = Metrics(y_va, stack.predict_proba(val))
    print(f"stacking: macro-F1 {m.macro_f1():.3}")


# this shows us next we have to do is to actually use the hyperparameters search class to choose the best params overall, no
# test except the specific one, includes it





"""
# softvote ensamble
❯ python3 ensamble.py
epoch 1: train loss 2.65, val loss 2.38, val acc 0.512
epoch 2: train loss 2.28, val loss 2.16, val acc 0.507
epoch 3: train loss 2.12, val loss 2.01, val acc 0.597
epoch 4: train loss 1.97, val loss 1.87, val acc 0.611
epoch 5: train loss 1.85, val loss 1.82, val acc 0.609
epoch 6: train loss 1.79, val loss 1.71, val acc 0.631
epoch 7: train loss 1.7, val loss 1.65, val acc 0.5
epoch 8: train loss 1.65, val loss 1.63, val acc 0.668
epoch 9: train loss 1.59, val loss 1.5, val acc 0.694
epoch 10: train loss 1.53, val loss 1.44, val acc 0.702
epoch 11: train loss 1.48, val loss 1.42, val acc 0.7
epoch 12: train loss 1.45, val loss 1.39, val acc 0.717
epoch 13: train loss 1.43, val loss 1.33, val acc 0.745
epoch 14: train loss 1.38, val loss 1.27, val acc 0.751
epoch 15: train loss 1.35, val loss 1.24, val acc 0.763
CNN 0.5 s: macro-F1 0.655, balanced acc 0.705
epoch 1: train loss 2.66, val loss 2.41, val acc 0.471
epoch 2: train loss 2.29, val loss 2.17, val acc 0.561
epoch 3: train loss 2.13, val loss 2.04, val acc 0.618
epoch 4: train loss 1.97, val loss 1.9, val acc 0.574
epoch 5: train loss 1.85, val loss 1.8, val acc 0.587
epoch 6: train loss 1.78, val loss 1.73, val acc 0.621
epoch 7: train loss 1.68, val loss 1.69, val acc 0.437
epoch 8: train loss 1.63, val loss 1.58, val acc 0.683
epoch 9: train loss 1.56, val loss 1.48, val acc 0.716
epoch 10: train loss 1.49, val loss 1.41, val acc 0.726
epoch 11: train loss 1.44, val loss 1.4, val acc 0.739
epoch 12: train loss 1.39, val loss 1.33, val acc 0.741
epoch 13: train loss 1.37, val loss 1.31, val acc 0.762
epoch 14: train loss 1.32, val loss 1.25, val acc 0.763
epoch 15: train loss 1.29, val loss 1.19, val acc 0.798
CNN 1.0 s: macro-F1 0.672, balanced acc 0.723
epoch 1: train loss 2.66, val loss 2.43, val acc 0.312
epoch 2: train loss 2.31, val loss 2.19, val acc 0.5
epoch 3: train loss 2.13, val loss 2.06, val acc 0.568
epoch 4: train loss 1.99, val loss 1.94, val acc 0.58
epoch 5: train loss 1.88, val loss 1.83, val acc 0.573
epoch 6: train loss 1.82, val loss 1.76, val acc 0.631
epoch 7: train loss 1.73, val loss 1.72, val acc 0.58
epoch 8: train loss 1.68, val loss 1.63, val acc 0.671
epoch 9: train loss 1.61, val loss 1.57, val acc 0.701
epoch 10: train loss 1.54, val loss 1.46, val acc 0.721
epoch 11: train loss 1.48, val loss 1.42, val acc 0.751
epoch 12: train loss 1.43, val loss 1.37, val acc 0.742
epoch 13: train loss 1.41, val loss 1.43, val acc 0.722
epoch 14: train loss 1.35, val loss 1.31, val acc 0.759
epoch 15: train loss 1.31, val loss 1.21, val acc 0.774
CNN 2.0 s: macro-F1 0.629, balanced acc 0.682
epoch 1: train loss 2.67, val loss 2.43, val acc 0.242
epoch 2: train loss 2.3, val loss 2.16, val acc 0.486
epoch 3: train loss 2.13, val loss 2.09, val acc 0.526
epoch 4: train loss 1.99, val loss 1.96, val acc 0.542
epoch 5: train loss 1.89, val loss 1.84, val acc 0.553
epoch 6: train loss 1.83, val loss 1.81, val acc 0.599
epoch 7: train loss 1.76, val loss 1.74, val acc 0.581
epoch 8: train loss 1.71, val loss 1.69, val acc 0.656
epoch 9: train loss 1.66, val loss 1.63, val acc 0.646
epoch 10: train loss 1.59, val loss 1.56, val acc 0.648
epoch 11: train loss 1.55, val loss 1.52, val acc 0.677
epoch 12: train loss 1.52, val loss 1.49, val acc 0.654
epoch 13: train loss 1.48, val loss 1.49, val acc 0.684
epoch 14: train loss 1.42, val loss 1.42, val acc 0.708
epoch 15: train loss 1.39, val loss 1.33, val acc 0.717
CNN 4.0 s: macro-F1 0.553, balanced acc 0.602
soft voting: macro-F1 0.69, balanced acc 0.736
error correlation between windows:
 [[1.         0.64839913 0.53146637 0.42008711]
 [0.64839913 1.         0.60992387 0.50420231]
 [0.53146637 0.60992387 1.         0.69035381]
 [0.42008711 0.50420231 0.69035381 1.        ]]
# added the current stacking method with the set hyperparameters
/home/simon/Desktop/School/semester9/FYS-STK4155/projects/FYSSTK4155-project3/.venv/lib/python3.14/site-packages/sklearn/linear_model/_logistic.py:599: ConvergenceWarning: lbfgs failed to converge after 2000 iteration(s) (status=1):
STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT

Increase the number of iterations to improve the convergence (max_iter=2000).
You might also want to scale the data as shown in:
    https://scikit-learn.org/stable/modules/preprocessing.html
Please also refer to the documentation for alternative solver options:
    https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
  n_iter_i = _check_optimize_result(
stacking (optimistic, meta-model fitted on val): macro-F1 0.938

"""




