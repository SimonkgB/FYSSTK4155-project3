
# plan for tmrw
# make a metrics class which has caalables for.... fuck lets jsut write it out

from sklearn.metrics import confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score

class Metrics:
    def __init__(self) -> None:
        pass

    def accuracy(self):
        return ...

    def balanced_accuaracy(self):
        return ...

    def macro_f1(self):
        return ...

    def confusion_matrix(self):
        return ...

    def roc(self):
        return ...

    def logloss(self):
        return ...

# for most of these there exist packs t ouse


    def summary(self):
        # returns a print of all or the relevant metrics in one in one callable, for simplicity




# whatever hyperparameter search should prob be in here aswell