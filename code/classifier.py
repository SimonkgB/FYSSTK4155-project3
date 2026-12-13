import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import N_CLASSES, Config
from plot_style import legend_style
from GravitySpyLoader import GlitchDataset




class Trainer:
    def __init__(self, config: Config, class_weights: torch.Tensor | None = None, patience: int = 10):
        # tried to rewrite the example func in Networks.py to a class for propper testing, no longer a pofc
        self.config = config
        self.class_weights = class_weights
        self.history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        self.best_epoch = 0
        self.loss_fn: nn.Module = nn.CrossEntropyLoss()
        self.optimizer: torch.optim.Optimizer | None = None
        self.patience = patience

    def make_optimizer(self, model: nn.Module):
        p = model.parameters()
        lr = self.config.lr
        wd = self.config.weight_decay
        return torch.optim.Adam(p, lr=lr, weight_decay=wd)

    def train_epoch(self, model: nn.Module, loader) -> float:
        """One run over the training data"""
        model.train()
        total = 0.0
        n = 0
        # training loop
        for xb, yb in loader:
            self.optimizer.zero_grad()
            loss = self.loss_fn(model(xb), yb)
            loss.backward()
            self.optimizer.step()
            total += loss.item() * len(yb)
            n += len(yb)
        return total / n

    def evaluate(self, model: nn.Module, loader) -> tuple[float, float]:
        """(loss, accuracy) not using gradient updates.
        model.eval() to turn off dropout and batchnorm updates.
        otherwise the loop for evaluation is the same as training, but saying eval and nograd
        stops it from updating the -till now steps of the model"""
        model.eval()
        total = 0.0
        correct = 0
        n = 0
        with torch.no_grad():
            for xb, yb in loader:
                logits = model(xb)
                total += self.loss_fn(logits, yb).item() * len(yb)
                correct += (logits.argmax(dim=1) == yb).sum().item()
                n += len(yb)
        return total / n, correct / n

    def fit(self, model: nn.Module, train: GlitchDataset, val: GlitchDataset | None = None) -> nn.Module:
        """this is actual full loop with val
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
        for: deepcopy of state_dict(), without it the "best" weights kept updating
        """
        w = self.class_weights
        self.loss_fn = nn.CrossEntropyLoss(weight=w)
        self.optimizer = self.make_optimizer(model)
        self.history = {"train_loss": [], "val_loss": [], "val_acc": []}

        train_loader = DataLoader(train, batch_size=self.config.batch_size, shuffle=True)

        val_loader = DataLoader(val, batch_size=256)

        best_loss, best_state, wait = float("inf"), None, 0
        for epoch in range(1, self.config.epochs + 1):
            tr_loss = self.train_epoch(model, train_loader)
            self.history["train_loss"].append(tr_loss)
            va_loss, va_acc = self.evaluate(model, val_loader)
            self.history["val_loss"].append(va_loss)
            self.history["val_acc"].append(va_acc)
            if True:
                print(f"epoch {epoch}: train loss {tr_loss:.3}, val loss {va_loss:.3}, val acc {va_acc:.3}")

            if va_loss < best_loss:
                best_loss = va_loss
                wait = 0
                self.best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            else:
                wait += 1
                if wait >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        return model

    def plot_history(self, ax=None, label: str = ""):
        """Learning curve: train loss (dashed) and validation loss (solid) per epoch."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        epochs = range(1, len(self.history["train_loss"]) + 1)
        line = ax.plot(epochs, self.history["val_loss"], label=f"{label} val")[0]
        ax.plot(epochs, self.history["train_loss"], "--", color=line.get_color(), label=f"{label} train")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.legend(fontsize=7, **legend_style)
        return ax



# WHAST NEXT
# need classifiers for sklearn and torch
# sklearn for teh grad boost and/or forrest (dunno what i wanna do yet). Torch for what we already have,
# do  torch first then

# i dont know if we are going ot need to do large amount of parallelisation, we need to see how long propper runs
# takes when we get to that point


class TorchClassifier():
    """Wraps an nn.Module (LR / FFNN / CNN) + Trainer behind the Classifier interface."""

    def __init__(self, network: nn.Module, trainer: Trainer, name: str):
        self.network = network
        self.trainer = trainer
        self.name = name

    def fit(self, train, val=None):
        self.trainer.fit(self.network, train, val)
        return self

    def predict_proba(self, data):
        self.network.eval()
        probs = []
        with torch.no_grad():
            for xb, _ in DataLoader(data, batch_size=256, shuffle=False):
                probs.append(torch.softmax(self.network(xb), dim=1))
        return torch.cat(probs).numpy()

    def n_params(self):
        gaaah = 0
        for p in self.network.parameters():
            if p.requires_grad:
                gaaah += p.numel()
        return gaaah




class SklearnClassifier():
    """wrap sklearn estimators HistGradientBoostingClassifier, RandomForestClassifier,
    LogisticRegression for cross-checks alltogether"""

    def __init__(self, estimator, name: str):
        self.estimator = estimator
        self.name = name

    def fit(self, train, val=None):
        X, y = train.numpy()
        self.estimator.fit(X, y) # val will not be used, but similarly to other stuff
                # we leave it in for similarity
        return self

    def predict_proba(self, data):
        X, _ = data.numpy()
        p = self.estimator.predict_proba(X)
        out = np.zeros((len(X), N_CLASSES))
        out[:, self.estimator.classes_] = p
        return out

    def n_params(self):
        """
        AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
        # used for: gave the idea of using 'if hasattr', could also easily just define some new
        variable, but this is nice and generalise
        """
        est = self.estimator
        if hasattr(est, "coef_"): # LogisticRegression
            return int(est.coef_.size + est.intercept_.size)
        if hasattr(est, "_predictors"): # HistGradientBoosting
            sssumm = 0
            for it in est._predictors:
                for p in it:
                    sssumm+=p.nodes.shape[0]
            return int(sssumm)
        if hasattr(est, "estimators_"):# RandomForest / GradientBoosting
            est_sum = 0
            for t in np.ravel(est.estimators_):
                est_sum += t.tree_.node_count
            return int(est_sum)
