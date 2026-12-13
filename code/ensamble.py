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
    def __init__(self, members, views = None):
        self.members = members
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
        return np.mean(self.member_probas(data), axis=0)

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
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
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

