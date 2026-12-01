from config import Config, DURATIONS, N_CLASSES, set_seed
from GravitySpyLoader import GravitySpyData, GlitchDataset, build_datasets, class_weights
from classifier import TorchClassifier, Trainer, SklearnClassifier
from Networks import LogisticRegressionNet, FFNN, CNN, MultiViewCNN
from evaluation import Metrics, HyperparameterSearch
from ensamble import SoftVoting, Stacking, member_data

from dataclasses import replace
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier


config = Config(views=DURATIONS, epochs=1)
set_seed(config.seed)
data = GravitySpyData(config)
data.load()


# flat data for LR / FFNN, images for the CNN
train_f, val_f, _ = build_datasets(data, flat=True, pool=config.pool)
train_i, val_i, _ = build_datasets(data, flat=False)
w = class_weights(train_f.y.numpy())
y_va = val_f.y.numpy()




# small training subsets so it runs fast
train_f = GlitchDataset(train_f.x[:500], train_f.y[:500])
train_i = GlitchDataset(train_i.x[:500], train_i.y[:500])






# LR
lr = TorchClassifier(LogisticRegressionNet(train_f.x.shape[1]), Trainer(config, class_weights=w), name="LR")
lr.fit(train_f, val_f)
print("LR", Metrics(y_va, lr.predict_proba(val_f)).summary())




# hyperparameter search,,, tiny
def build(params):
    cfg = replace(config, **params)
    return TorchClassifier(LogisticRegressionNet(train_f.x.shape[1]),
                           Trainer(cfg, class_weights=w), name=f"LR {params}")

search = HyperparameterSearch(build, {"lr": [1e-3, 1e-2]})
search.run(train_f, val_f)
best_config = replace(config, **search.best_params)
print("search best:", search.best_params)
for row in search.results:
    print(row["lr"], row["macro_f1"])



# FFNN
net = FFNN(train_f.x.shape[1], hidden=(128,), activation="relu", n_classes=N_CLASSES)
ffnn = TorchClassifier(net, Trainer(config, class_weights=w), name="FFNN")
ffnn.fit(train_f, val_f)
print("FFNN", Metrics(y_va, ffnn.predict_proba(val_f)).summary())




# sklearn models through SklearnClassifier
sk_lr = SklearnClassifier(LogisticRegression(class_weight="balanced", max_iter=200), name="LR (sklearn)")
sk_lr.fit(train_f, val_f)
print("LR (sklearn)", Metrics(y_va, sk_lr.predict_proba(val_f)).summary(), "n_params", sk_lr.n_params())

rf = SklearnClassifier(RandomForestClassifier(n_estimators=20, class_weight="balanced", n_jobs=-1,
                                            random_state=config.seed), name="RF")
rf.fit(train_f, val_f)
print("RF", Metrics(y_va, rf.predict_proba(val_f)).summary(), "n_params", rf.n_params())

gb = SklearnClassifier(HistGradientBoostingClassifier(max_iter=5, class_weight="balanced",
                                                random_state=config.seed), name="HistGB")
gb.fit(train_f, val_f)
print("HistGB", Metrics(y_va, gb.predict_proba(val_f)).summary(), "n_params", gb.n_params())




# one single-view CNN per window
members = []
for v in range(4):
    cnn = TorchClassifier(CNN(in_channels=1), Trainer(config, class_weights=w), name=f"CNN {DURATIONS[v]}")
    cnn.fit(member_data(train_i, v), member_data(val_i, v))
    members.append(cnn)
    print(cnn.name, Metrics(y_va, cnn.predict_proba(member_data(val_i, v))).summary())

# multiviewCNN
mv = TorchClassifier(MultiViewCNN(n_views=4), Trainer(config, class_weights=w), name="MultiViewCNN")
mv.fit(train_i, val_i)
print("MultiViewCNN", Metrics(y_va, mv.predict_proba(val_i)).summary())




# ensembles
vote = SoftVoting(members, views=[0, 1, 2, 3])
print("soft voting", Metrics(y_va, vote.predict_proba(val_i)).summary())
print(vote.error_correlation(val_i).round(2))

stack = Stacking(members, views=[0, 1, 2, 3]).fit(train_i, val_i)
print("stacking", Metrics(y_va, stack.predict_proba(val_i)).summary(), "n_params", stack.n_params())







# all these work
# took the separated examples and moved them together
"""
❯ python3 main.py
epoch 1: train loss 1.26, val loss 6.7, val acc 0.183
LR {'accuracy': 0.1829787234042553, 'accuracy_se': 0.011279712920203973, 'balanced_accuracy': 0.14483595925529621, 'macro_f1': 0.04553705780592579, 'roc_auc_macro': 0.5718819830859408, 'log_loss': 6.003959655761719}
epoch 1: train loss 1.26, val loss 6.7, val acc 0.183
[1/2] {'lr': 0.001}  macro_f1 = 0.0455)
epoch 1: train loss 0.656, val loss 39.4, val acc 0.303
[2/2] {'lr': 0.01}  macro_f1 = 0.0838)
search best: {'lr': 0.01}
0.001 0.04553705780592579
0.01 0.08383014619262391
epoch 1: train loss 1.24, val loss 6.22, val acc 0.193
FFNN {'accuracy': 0.19319148936170213, 'accuracy_se': 0.011517555067084647, 'balanced_accuracy': 0.16573937011893217, 'macro_f1':0.0463053983516618, 'roc_auc_macro': 0.5929763440427761, 'log_loss': 5.742383003234863}
epoch 1: train loss 2.91, val loss 3.11, val acc 0.0111
CNN 0.5 {'accuracy': 0.011063829787234043, 'accuracy_se': 0.0030515320822635202, 'balanced_accuracy': 0.040373230673938214, 'macro_f1': 0.00746853837783911, 'roc_auc_macro': 0.5786849251150876, 'log_loss': 3.103379726409912}
epoch 1: train loss 2.78, val loss 3.1, val acc 0.0774
CNN 1.0 {'accuracy': 0.0774468085106383, 'accuracy_se': 0.007797915726007752, 'balanced_accuracy': 0.0877236358531979, 'macro_f1': 0.022022704733963533, 'roc_auc_macro': 0.5539490375733622, 'log_loss': 3.0825724601745605}
epoch 1: train loss 2.61, val loss 3.09, val acc 0.0136
CNN 2.0 {'accuracy': 0.013617021276595745, 'accuracy_se': 0.003380997965243019, 'balanced_accuracy': 0.04595222295952223, 'macro_f1': 0.0026362408926945535, 'roc_auc_macro': 0.5179924658778952, 'log_loss': 3.0695176124572754}
epoch 1: train loss 2.82, val loss 3.06, val acc 0.0477
CNN 4.0 {'accuracy': 0.04765957446808511, 'accuracy_se': 0.006215159191032647, 'balanced_accuracy': 0.08989406039095481, 'macro_f1': 0.015935401778663136, 'roc_auc_macro': 0.5621518667276676, 'log_loss': 3.0448625087738037}
epoch 1: train loss 1.68, val loss 3.11, val acc 0.24
MultiViewCNN {'accuracy': 0.24, 'accuracy_se': 0.012459295427639216, 'balanced_accuracy': 0.1121433311214333, 'macro_f1': 0.03367155219856488, 'roc_auc_macro': 0.5218772837843585, 'log_loss': 3.0511107444763184}
soft voting {'accuracy': 0.07659574468085106, 'accuracy_se': 0.007758527858695817, 'balanced_accuracy': 0.06374419376244193, 'macro_f1': 0.01526628370223984, 'roc_auc_macro': 0.5511317591335954,'log_loss': 3.066321849822998}
[[1.   0.09 0.06 0.01]
 [0.09 1.   0.38 0.11]
 [0.06 0.38 1.   0.42]
 [0.01 0.11 0.42 1.  ]]
stacking {'accuracy': 0.5651063829787234, 'accuracy_se': 0.014462310780179346, 'balanced_accuracy': 0.5316285010930716, 'macro_f1': 0.44870027085396486, 'roc_auc_macro': 0.9281809031037301, 'log_loss': 1.8973648772184877} n_params 101310


# Forest and gradb
RF {'accuracy': 0.2919148936170213, 'accuracy_se': 0.013263310087208003, 'balanced_accuracy': 0.18165228931652289, 'macro_f1': 0.06956975485353269, 'roc_auc_macro': 0.5890359533669538, 'log_loss': 19.566564767229266} n_params 652
HistGB {'accuracy': 0.2902127659574468, 'accuracy_se': 0.013240470404730035, 'balanced_accuracy': 0.18055875303007732, 'macro_f1': 0.0565916417809157, 'roc_auc_macro': 0.5880900706540237, 'log_loss': 19.663215363405026} n_params 664
# well that was shite.
It was super slow (as expected), bet since this already is a small test with 500 train spect. we def have to use the nodes and do
som parallelising
"""