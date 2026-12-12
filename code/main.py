from config import Config, DURATIONS, N_CLASSES, set_seed
from GravitySpyLoader import GravitySpyData, GlitchDataset, build_datasets, class_weights
from classifier import TorchClassifier, Trainer, SklearnClassifier
from Networks import LogisticRegressionNet, FFNN, CNN, MultiViewCNN
from evaluation import Metrics, HyperparameterSearch
from ensamble import SoftVoting, Stacking, member_data

import pandas as pd
import joblib
from dataclasses import replace
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import time
from pathlib import Path

from plot_style import plot_style
plot_style()

# threads per model, from the timing runs on owl31 (64 cores, bench/bench.log on the node):
# the small torch nets gain nothing above 8, the CNNs little above 16, RF scales to all 64 cores,
# HistGB (OpenMP, not controlled by torch) little above 8
THREADS = {"lr": 8, "ffnn": 8, "rf": 64, "gb": 8, "cnn": 16}
torch.set_num_threads(THREADS["cnn"])




RESULTS = Path("results")
RESULTS.mkdir(parents=True, exist_ok=True)
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)



"""
AI used: UiO GPT: Qwen 3.8 (Alibaba)
for: replaced all the relative paths that was originally just the file name, but
it added RESULTS/ infront,
later update: used the same ai to move the weights into data/processed/ and
-glitch data into raw/ infront of all the processed data files
"""

# i think all of these will always stay on False locally, but the inverse for the node
RUN_LR = False
RUN_FFNN = False
RUN_TREES = False
RUN_GB = False
RUN_CNN_SEARCH = False
RUN_CNN = False
RUN_MULTIVIEW = False
RUN_ENSEMBLES = False
RUN_TEST = True
RUN_PLOTS = True


config = Config(views=DURATIONS, epochs=60)
P = f"_pool{config.pool}"     # file-name tag for the flat models (LR, FFNN, RF, HistGB)
set_seed(config.seed)
data = GravitySpyData(config)
data.load()


# flat data for LR / FFNN, images for the CNN
train_f, val_f, test_f = build_datasets(data, flat=True, pool=config.pool)
train_i, val_i, test_i = build_datasets(data, flat=False)
w = class_weights(train_f.y.numpy())
print(w)
y_va = val_f.y.numpy()




if RUN_LR:
    torch.set_num_threads(THREADS["lr"])
    t_lr_0 = time.time()
    # lr hyperparameter search
    def build(params):
        cfg = replace(config, **params)
        return TorchClassifier(LogisticRegressionNet(train_f.x.shape[1]),
                               Trainer(cfg, class_weights=w), name=f"LR {params}")

    search = HyperparameterSearch(build, {"lr": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "weight_decay": [0.0, 1e-6, 1e-5, 1e-4, 1e-3]})
    search.run(train_f, val_f, PROCESSED / f"search_lr{P}.csv", PROCESSED / f"lr{P}.joblib")
    print("search best:", search.best_params)
    for row in search.results:
        print(row["lr"], row["weight_decay"], row["macro_f1"])

    lr = search.best_model
    print("LR", Metrics(y_va, lr.predict_proba(val_f)).summary())

    pd.DataFrame(lr.trainer.history).to_csv(PROCESSED / f"history_lr{P}.csv", index=False)
    print(f"LR took: {time.time()-t_lr_0:.0f} s")


if RUN_FFNN:
    # FFNN hyperparam  search
    torch.set_num_threads(THREADS["ffnn"])
    t_ffnn_0 = time.time()
    def build_ffnn(params):
        cfg = replace(config, lr=params["lr"], weight_decay=params["weight_decay"])
        net = FFNN(train_f.x.shape[1], hidden=params["hidden"],
                activation=params["activation"], n_classes=N_CLASSES)
        return TorchClassifier(net, Trainer(cfg, class_weights=w), name=f"FFNN {params}")

    search_ffnn = HyperparameterSearch(build_ffnn, {
    "hidden": [(128,), (256,), (256, 128), (512, 256, 128)],
    "activation": ["relu", "gelu", "tanh", "sigmoid"],
    "lr": [1e-4, 1e-3],
    "weight_decay": [0.0, 1e-4]})

    search_ffnn.run(train_f, val_f, PROCESSED / f"search_ffnn{P}.csv", PROCESSED / f"ffnn{P}.joblib")
    print("FFNN search best:", search_ffnn.best_params)

    ffnn = search_ffnn.best_model
    print("FFNN", Metrics(y_va, ffnn.predict_proba(val_f)).summary())

    pd.DataFrame(ffnn.trainer.history).to_csv(PROCESSED / f"history_ffnn{P}.csv", index=False)
    print(f"FFNN took: {time.time()-t_ffnn_0:.0f} s")

if RUN_TREES:
    # sklearn models through SklearnClassifier
    sk_lr = SklearnClassifier(LogisticRegression(class_weight="balanced", max_iter=200), name="LR (sklearn)")
    sk_lr.fit(train_f, val_f)
    print("LR (sklearn)", Metrics(y_va, sk_lr.predict_proba(val_f)).summary(), "n_params", sk_lr.n_params())

    # rf hyperparam search
    t_skc_0 = time.time()
    def build_rf(params):
        est = RandomForestClassifier(**params, class_weight="balanced", n_jobs=THREADS["rf"], random_state=config.seed)
        return SklearnClassifier(est, name=f"RF {params}")

    search_rf = HyperparameterSearch(build_rf, {"n_estimators": [200, 500],
            "max_depth": [None, 20], "max_features": ["sqrt", 0.1],
            "min_samples_leaf": [1, 5]})
    search_rf.run(train_f, val_f, PROCESSED / f"search_rf{P}.csv", PROCESSED / f"rf{P}.joblib")
    print("RF search best:", search_rf.best_params)

    rf = search_rf.best_model
    print("RF", Metrics(y_va, rf.predict_proba(val_f)).summary(), "n_params", rf.n_params())

    print(f"RF took: {time.time()-t_skc_0:.0f} s")

if RUN_GB:
    # gb hyperparam search
    # HistGB uses OpenMP threads, torch.set_num_threads does not reach them
    gb_limit = threadpool_limits(limits=THREADS["gb"], user_api="openmp")
    t_gb_0 = time.time()
    def build_gb(params):
        """
        AI used: Open AI chatgpt (i couldnt find the name of the free version model)
        for what: aparantly using classweight there are huge computational costs
        description from the ai: With class weights, sklearn 1.9 passes per-sample weights into the binning step.
        -It then computes a weighted percentile for each of the 5880 features, and that is extremely slow.
        -This looks like a performance problem in that sklearn version.
        Did this fix the problem? YES absolutly, 1 iteration now takes 19s
        note: i dont know if ill have time to look for a description if its exaclty what it said was the problem
        -but it fixed it, this will prob reduce the models performance, but will have to do.
        - new update: its only an issue in sklearn 1.9, so we downgraded to 1.8.0
        """
        est = HistGradientBoostingClassifier(**params, max_iter=200, early_stopping=True,
                                            l2_regularization=1.0, random_state=config.seed,
                                            class_weight="balanced")
        return SklearnClassifier(est, name=f"HistGB {params}")

    search_gb = HyperparameterSearch(build_gb, {"learning_rate": [0.05, 0.1], "max_depth": [None, 6]})
    search_gb.run(train_f, val_f, PROCESSED / f"search_gb{P}.csv", PROCESSED / f"gb{P}.joblib")
    print("HistGB search best:", search_gb.best_params)

    gb = search_gb.best_model
    print("HistGB", Metrics(y_va, gb.predict_proba(val_f)).summary(), "n_params", gb.n_params())

    print(f"GB took: {time.time()-t_gb_0:.0f} s")
    gb_limit.restore_original_limits()


if RUN_CNN_SEARCH:
    torch.set_num_threads(THREADS["cnn"])
    t_cs_0 = time.time()
    def build_cnn(params):
        cfg = replace(config, lr=params["lr"], weight_decay=params["weight_decay"])
        net = CNN(in_channels=1, channels=params["channels"], dropout=params["dropout"])
        return TorchClassifier(net, Trainer(cfg, class_weights=w), name=f"CNN {params}")

    search_cnn = HyperparameterSearch(build_cnn, {
        "lr": [1e-4, 1e-3], "weight_decay": [0.0, 1e-4],
        "channels": [(16, 32, 64), (32, 64, 128)], "dropout": [0.0, 0.3]})
    search_cnn.run(member_data(train_i, 1), member_data(val_i, 1),
                   PROCESSED / "search_cnn.csv", PROCESSED / "cnn_search_best.joblib")
    print("CNN search best:", search_cnn.best_params)

    print(f"CNN search took: {time.time()-t_cs_0:.0f} s")


# the final CNNs (all four windows and the multi-view CNN) use the best settings of the CNN search,
# read from its csv so this also works when the search ran in an earlier job
if RUN_CNN or RUN_MULTIVIEW:
    import ast
    search_csv = PROCESSED / "search_cnn.csv"
    if not search_csv.exists():
        raise FileNotFoundError(f"{search_csv} missing: run RUN_CNN_SEARCH first")
    rows = pd.read_csv(search_csv)
    best = rows.loc[rows["macro_f1"].idxmax()]
    cnn_params = {"lr": float(best["lr"]), "weight_decay": float(best["weight_decay"]),
                  "channels": ast.literal_eval(best["channels"]), "dropout": float(best["dropout"])}
    print(f"final CNNs use {cnn_params} (val macro_f1 {best['macro_f1']:.3} in the search)")
    cnn_config = replace(config, lr=cnn_params["lr"], weight_decay=cnn_params["weight_decay"])

if RUN_CNN:
    torch.set_num_threads(THREADS["cnn"])
    t_cnn1_0 = time.time()
    # one single-view CNN per window
    for v in range(4):
        set_seed(config.seed)
        net = CNN(in_channels=1, channels=cnn_params["channels"], dropout=cnn_params["dropout"])
        cnn = TorchClassifier(net, Trainer(cnn_config, class_weights=w), name=f"CNN {DURATIONS[v]}")
        cnn.fit(member_data(train_i, v), member_data(val_i, v))
        print(cnn.name, Metrics(y_va, cnn.predict_proba(member_data(val_i, v))).summary())
        joblib.dump(cnn, PROCESSED / f"cnn_{DURATIONS[v]}.joblib")
        pd.DataFrame(cnn.trainer.history).to_csv(PROCESSED / f"history_cnn_{DURATIONS[v]}.csv", index=False)
    print(f"cnn single took: {time.time()-t_cnn1_0:.0f} s")


if RUN_MULTIVIEW:
    torch.set_num_threads(THREADS["cnn"])
    t_mv_0 = time.time()
    # multiviewCNN
    set_seed(config.seed)
    net = MultiViewCNN(n_views=4, channels=cnn_params["channels"], dropout=cnn_params["dropout"])
    mv = TorchClassifier(net, Trainer(cnn_config, class_weights=w), name="MultiViewCNN")
    mv.fit(train_i, val_i)
    print("MultiViewCNN", Metrics(y_va, mv.predict_proba(val_i)).summary())
    joblib.dump(mv, PROCESSED / "multiview.joblib")
    pd.DataFrame(mv.trainer.history).to_csv(PROCESSED / "history_multiview.csv", index=False)
    print(f"multiview took: {time.time()-t_mv_0:.0f} s")



if RUN_ENSEMBLES:
    torch.set_num_threads(THREADS["cnn"])
    # the 4 single-view CNNs saved by RUN_CNN
    members = []
    for d in DURATIONS:
        members.append(joblib.load(PROCESSED / f"cnn_{d}.joblib"))

    vote = SoftVoting(members, views=[0, 1, 2, 3])
    print("soft voting", Metrics(y_va, vote.predict_proba(val_i)).summary())
    print(vote.error_correlation(val_i).round(3))

    stack = Stacking(members, views=[0, 1, 2, 3]).fit(train_i, val_i)
    print("stacking", Metrics(y_va, stack.predict_proba(val_i)).summary(), "n_params", stack.n_params())
    joblib.dump(stack, PROCESSED / "stacking.joblib")



if RUN_TEST:
    torch.set_num_threads(THREADS["cnn"])
    import matplotlib.pyplot as plt
    y_te = test_f.y.numpy()
    rows = []
    metrics = {}
    # load all models from results and run it on the test data
    test_models = []
    test_models.append(("LR", joblib.load(PROCESSED / f"lr{P}.joblib"), test_f))
    test_models.append(("FFNN", joblib.load(PROCESSED / f"ffnn{P}.joblib"), test_f))
    test_models.append(("RF", joblib.load(PROCESSED / f"rf{P}.joblib"), test_f))
    test_models.append(("HistGB", joblib.load(PROCESSED / f"gb{P}.joblib"), test_f))
    members = []
    for v in range(4):
        cnn = joblib.load(PROCESSED / f"cnn_{DURATIONS[v]}.joblib")
        members.append(cnn)
        test_models.append((f"CNN {DURATIONS[v]} s", cnn, member_data(test_i, v)))
    test_models.append(("MultiViewCNN", joblib.load(PROCESSED / "multiview.joblib"), test_i))
    test_models.append(("softvoting", SoftVoting(members, views=[0, 1, 2, 3]), test_i))
    test_models.append(("stacking", joblib.load(PROCESSED / "stacking.joblib"), test_i))

    for name, model, test_data in test_models:
        m = Metrics(y_te, model.predict_proba(test_data), data.classes)
        metrics[name] = m
        rows.append({"model": name, **m.summary(), "n_params": model.n_params()})
        file_name = name.replace(" ", "_")
        m.per_class_report().to_csv(PROCESSED / f"per_class_{file_name}.csv")

        ax = m.plot_confusion_matrix()
        ax.set_title(f"{name} (test)")
        plt.savefig(RESULTS / f"confusion_{file_name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    table = pd.DataFrame(rows)
    table.to_csv(PROCESSED / "test_results.csv", index=False)
    print(table.round(3).to_string(index=False))




    # ROC with all classes used best model
    ax = metrics["MultiViewCNN"].plot_roc()
    ax.set_title("MultiViewCNN, one-vs-rest (test)")
    plt.savefig(RESULTS / "roc_multiview_per_class.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ROc models compared
    ax = None
    for name in ["LR", "FFNN", "RF", "HistGB", "MultiViewCNN", "stacking"]:
        ax = metrics[name].plot_roc(ax=ax, per_class=False, label=name)
    ax.set_title("micro-averaged ROC (test)")
    plt.savefig(RESULTS / "roc_models.png", dpi=150, bbox_inches="tight")
    plt.close()

    # per-class F1 models and classes
    namees = {}
    for name, m in metrics.items():
        namees[name] = m.per_class_report()["f1"]
    f1 = pd.DataFrame(namees)
    f1.to_csv(PROCESSED / "per_class_f1.csv")
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(f1.values, cmap="viridis", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(f1.columns)), f1.columns, rotation=90)
    ax.set_yticks(range(len(f1.index)), f1.index)
    fig.colorbar(im, ax=ax, label="F1 (test)")
    plt.savefig(RESULTS / "per_class_f1.png", dpi=150, bbox_inches="tight")
    plt.close()


    # misclassified test samples of the best 1s model
    m = metrics["MultiViewCNN"]
    wrong = np.where(m.y_pred != m.y_true)[0]
    rng = np.random.default_rng(config.seed)
    picks = rng.choice(wrong, size=12, replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    for ax, n in zip(axes.ravel(), picks):
        ax.imshow(test_i.x[n, 1], cmap="gray", aspect="auto")
        ax.set_title(f"true: {data.classes[m.y_true[n]]}\npred: {data.classes[m.y_pred[n]]}", fontsize=9)
        ax.axis("off")
    plt.savefig(RESULTS / "misclassified_multiview.png", dpi=150, bbox_inches="tight")
    plt.close()

    # random forest feature importances
    rf = joblib.load(PROCESSED / f"rf{P}.joblib")
    h = test_i.x.shape[2] // config.pool
    w = test_i.x.shape[3] // config.pool
    imp = rf.estimator.feature_importances_.reshape(len(DURATIONS), h, w)
    fig, axes = plt.subplots(1, len(DURATIONS), figsize=(14, 3))
    for v, ax in enumerate(axes):
        im = ax.imshow(imp[v], cmap="magma", vmin=0, vmax=imp.max(), aspect="auto")
        ax.set_title(f"{DURATIONS[v]} s")
        ax.axis("off")
    fig.colorbar(im, ax=axes, label="impurity importance")
    plt.savefig(RESULTS / "rf_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # cnn output of the first conv block for one test image ,,, feature maps
    cnn = joblib.load(PROCESSED / "cnn_1.0.joblib").network.eval()
    n = picks[0]
    x = test_i.x[n:n + 1, 1:2]
    with torch.no_grad():
        maps = cnn.conv[0](x)[0]
    n_cols = 9
    n_rows = int(np.ceil((maps.shape[0] + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2 * n_rows))
    axes = axes.ravel()
    axes[0].imshow(x[0, 0], cmap="gray", aspect="auto")
    axes[0].set_title("input")
    for k in range(maps.shape[0]):
        axes[k + 1].imshow(maps[k], cmap="viridis", aspect="auto")
        axes[k + 1].set_title(f"filter {k}", fontsize=8)
    for ax in axes:
        ax.axis("off")
    plt.savefig(RESULTS / "cnn_feature_maps.png", dpi=150, bbox_inches="tight")
    plt.close()

    # error correlation between the 4 single-window CNN
    rho = SoftVoting(members, views=[0, 1, 2, 3]).error_correlation(val_i)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(rho, cmap="viridis", vmin=0, vmax=1)
    labels = []
    for d in DURATIONS:
        labels.append(f"{d} s")
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, label="error correlation")
    plt.savefig(RESULTS / "error_correlation.png", dpi=150, bbox_inches="tight")
    plt.close()





if RUN_PLOTS:
    import matplotlib.pyplot as plt

    # heat maps
    heatmaps = [(f"lr{P}", "lr", "weight_decay", {}),
                (f"ffnn{P}", "activation", "hidden", {"lr": 1e-4, "weight_decay": 0.0}),
                (f"ffnn{P}", "activation", "hidden", {"lr": 1e-3, "weight_decay": 0.0}),
                (f"rf{P}", "max_features", "min_samples_leaf", {}),
                (f"gb{P}", "learning_rate", "max_depth", {}),
                ("cnn", "lr", "weight_decay", {})]
    for name, row, col, fixed in heatmaps:
        search = HyperparameterSearch(None, {})
        search.results = pd.read_csv(PROCESSED / f"search_{name}.csv").to_dict("records")
        ax = search.plot_heatmap(row, col, fixed=fixed)
        tag = ""
        for k, v in fixed.items():
            tag += f"_{k}{v}"
        ax.set_title(f"{name} {fixed}" if fixed else name)
        plt.savefig(RESULTS / f"heatmap_{name}{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()

    # learning curves
    ax = None
    for name in [f"lr{P}", f"ffnn{P}", "multiview"]:
        ax = joblib.load(PROCESSED / f"{name}.joblib").trainer.plot_history(ax=ax, label=name)
    plt.savefig(RESULTS / "history_lr_ffnn_multiview.png", dpi=150, bbox_inches="tight")
    plt.close()

    ax = None
    for d in DURATIONS:
        ax = joblib.load(PROCESSED / f"cnn_{d}.joblib").trainer.plot_history(ax=ax, label=f"CNN {d} s")
    plt.savefig(RESULTS / "history_cnn.png", dpi=150, bbox_inches="tight")
    plt.close()




# Note:
# running FFNN on the node with 400 cores and 1.5TB mem it is SUPER slow, sooooooooooooooo.
# we need to figure out a balancing for all runns :/
# wile the FFNN was super slow on the node
# rf took 4.92 s vs 43.2 s (max iter 10) so very good for it
# it seems like gb runs on ~1 core, so node is .... hmm





"""
# final testings:
❯ python3 code/main.py
       model  accuracy  accuracy_se  balanced_accuracy  macro_f1  roc_auc_macro  log_loss  n_params
          LR     0.914        0.008              0.832     0.837          0.979     0.356   2094422
        FFNN     0.943        0.007              0.868     0.875          0.994     0.246  12188566
          RF     0.917        0.008              0.837     0.842          0.997     0.512    465562
      HistGB     0.907        0.009              0.784     0.781          0.989     0.403    140086
   CNN 0.5 s     0.850        0.011              0.865     0.784          0.988     0.623     24838
   CNN 1.0 s     0.895        0.009              0.888     0.822          0.992     0.459     24838
   CNN 2.0 s     0.892        0.009              0.879     0.803          0.990     0.467     24838
   CNN 4.0 s     0.859        0.010              0.857     0.788          0.990     0.552     24838
MultiViewCNN     0.935        0.007              0.933     0.887          0.997     0.241     99286
  softvoting     0.907        0.009              0.898     0.831          0.992     0.476     99352
    stacking     0.935        0.007              0.896     0.875          0.998     0.296    101310
"""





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