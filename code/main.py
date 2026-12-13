"""
AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
for: replaced all the relative paths that was originally just the file name, but
it added RESULTS/ infront,
later update: used the same ai to move the weights into data/processed/ and
-glitch data into raw/ infront of all the processed data files
"""
from config import Config, DURATIONS, N_CLASSES, set_seed
from GravitySpyLoader import GravitySpyData, GlitchDataset, build_datasets, class_weights
from classifier import TorchClassifier, Trainer, SklearnClassifier
from Networks import LogisticRegressionNet, FFNN, CNN, MultiViewCNN
from evaluation import (Metrics, HyperparameterSearch, paired_bootstrap, bootstrap_intervals, mcnemar,
                        plot_class_heatmap)
from ensamble import SoftVoting, Stacking, member_data
from plot_style import plot_style, legend_style, markers

import time
from dataclasses import replace
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

plot_style()


# the training stages are False locally and switched on for the node
RUN_LR = False
RUN_FFNN = False
RUN_TREES = False         # sklearn LR cross-check and the random forest search
RUN_GB = False
RUN_CNN_SEARCH = False    # on the 1.0 s window only
RUN_CNN = False           # the four single-window CNNs at the best search setting
RUN_MULTIVIEW = False
RUN_CNN_LONG = False      # the 1.0 s CNN with 120 instead of 60 epochs
RUN_ENSEMBLES = False
RUN_SEEDS = False         # the flat models refitted with other seeds at their selected hyperparameters
RUN_CNN_SEEDS = False     # the CNNs and multi-view CNN with other seeds (in parallel), scored with their ensembles
RUN_TEST = True
RUN_PLOTS = True

# settings
# threads per model, from the timing runs on owl31 (64 cores, bench/bench.log on the node):
# the small torch nets gain nothing above 8, the CNNs little above 16, RF scales to all 64 cores,
THREADS = {"lr": 8, "ffnn": 8, "rf": 64, "gb": 8, "cnn": 16}
SEEDS = [2026, 1, 2, 3, 4]   # 2026 is the seed of the reported models

RESULTS = Path("results")
PROCESSED = Path("data/processed")
SEED_DIR = PROCESSED / "seeds"
for folder in (RESULTS, PROCESSED, SEED_DIR):
    folder.mkdir(parents=True, exist_ok=True)

config = Config(views=DURATIONS, epochs=60)
P = f"_pool{config.pool}"

# hyperparameter grids, and the file-name stem of each search (search_{stem}.csv, {stem}.joblib)
GRIDS = {
    # weight decay up to 1e-3 changed nothing (Adam rescales the small L2 term away), so the grid goes up to 1
    "lr": {"lr": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], "weight_decay": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]},

    "ffnn": {"hidden": [(128,), (256,), (256, 128), (512, 256, 128)],
             "activation": ["relu", "gelu", "tanh", "sigmoid"],
             "lr": [1e-4, 1e-3], "weight_decay": [0.0, 1e-4]},

    "rf": {"n_estimators": [200, 500], "max_depth": [None, 20], "max_features": ["sqrt", 0.1],
           "min_samples_leaf": [1, 5]},

    "gb": {"learning_rate": [0.05, 0.1], "max_depth": [None, 6]},

    "cnn": {"lr": [1e-4, 1e-3], "weight_decay": [0.0, 1e-4],
            "channels": [(16, 32, 64), (32, 64, 128)], "dropout": [0.0, 0.3]},
}

STEM = {"lr": f"lr{P}", "ffnn": f"ffnn{P}", "rf": f"rf{P}", "gb": f"gb{P}", "cnn": "cnn"}

# seconds per fit: the took lines in data/run.log divided by the number of fits in that search
# (LR 358 s / 25, FFNN 1568 s / 64, RF 293 s / 16, HistGB 812 s / 4, the four CNNs 9450 s / 4, multi-view 7275 s),
# threads: LR, FFNN, HistGB 8, RF 64, CNNs 16. The ensembles cost the four CNNs, the meta-model takes seconds
TRAIN_TIME = {"LR": 358 / 25, "FFNN": 1568 / 64, "RF": 293 / 16, "HistGB": 812 / 4,
              "MultiViewCNN": 7275, "softvoting": 9450, "stacking": 9450,
              "CNN 1.0 s long": 4928}   # the long run was on stjerne24, not owl31
for d in DURATIONS:
    TRAIN_TIME[f"CNN {d} s"] = 9450 / 4


set_seed(config.seed)
data = GravitySpyData(config)
data.load()
train_f, val_f, test_f = build_datasets(data, flat=True, pool=config.pool)
train_i, val_i, test_i = build_datasets(data, flat=False)
w = class_weights(train_f.y.numpy())
print(w)
y_va, y_te = val_f.y.numpy(), test_f.y.numpy()
n_flat = train_f.x.shape[1]


def build_lr(params, seed=config.seed):
    """
    AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
    for: dataclasses.replace, a modified copy of config instead of changing it in place
    """
    set_seed(seed)
    cfg = replace(config, seed=seed, **params)
    return TorchClassifier(LogisticRegressionNet(n_flat), Trainer(cfg, class_weights=w), name=f"LR {params}")


def build_ffnn(params, seed=config.seed):
    set_seed(seed)
    cfg = replace(config, seed=seed, lr=params["lr"], weight_decay=params["weight_decay"])
    net = FFNN(n_flat, hidden=params["hidden"], activation=params["activation"], n_classes=N_CLASSES)
    return TorchClassifier(net, Trainer(cfg, class_weights=w), name=f"FFNN {params}")


def build_rf(params, seed=config.seed):
    est = RandomForestClassifier(**params, class_weight="balanced", n_jobs=THREADS["rf"], random_state=seed)
    return SklearnClassifier(est, name=f"RF {params}")


def build_gb(params, seed=config.seed):
    """
    AI used: Open AI chatgpt (i couldnt find the name of the free version model, it litteraly doesnt say anywhere :/)
    for what: aparantly using classweight there are huge computational costs
    description from the ai: With class weights, sklearn 1.9 passes per-sample weights into the binning step.
    -It then computes a weighted percentile for each of the 5880 features, and that is extremely slow.
    -This looks like a performance problem in that sklearn version.
    Did this fix the problem? YES absolutly, 1 iteration now takes 19s
    - new update: its only an issue in sklearn 1.9, so we downgraded to 1.8.0
    """
    est = HistGradientBoostingClassifier(**params, max_iter=200, early_stopping=True, l2_regularization=1.0,
                                         random_state=seed, class_weight="balanced")
    return SklearnClassifier(est, name=f"HistGB {params}")


def build_cnn(params, seed=config.seed, epochs=config.epochs):
    """single-window CNN"""
    set_seed(seed)
    cfg = replace(config, seed=seed, epochs=epochs, lr=params["lr"], weight_decay=params["weight_decay"])
    net = CNN(in_channels=1, channels=params["channels"], dropout=params["dropout"])
    return TorchClassifier(net, Trainer(cfg, class_weights=w), name=f"CNN {params}")


def build_multiview(params, seed=config.seed):
    set_seed(seed)
    cfg = replace(config, seed=seed, lr=params["lr"], weight_decay=params["weight_decay"])
    net = MultiViewCNN(n_views=4, channels=params["channels"], dropout=params["dropout"])
    return TorchClassifier(net, Trainer(cfg, class_weights=w), name=f"MultiViewCNN {params}")


BUILD = {"lr": build_lr, "ffnn": build_ffnn, "rf": build_rf, "gb": build_gb, "cnn": build_cnn}


def save_history(model, file, folder=PROCESSED):
    """learning curve of a network (the trees have none)"""
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        pd.DataFrame(trainer.history).to_csv(folder / f"history_{file}.csv", index=False)


def run_search(name, train, val):
    """the grid search of one model family, the best model and its learning curve are saved"""
    t0 = time.time()
    model_file = "cnn_search_best" if name == "cnn" else STEM[name]
    search = HyperparameterSearch(BUILD[name], GRIDS[name])
    search.run(train, val, PROCESSED / f"search_{STEM[name]}.csv", PROCESSED / f"{model_file}.joblib")
    model = search.best_model
    print(f"{name} best {search.best_params}:", Metrics(val.y.numpy(), model.predict_proba(val)).summary(),
          "n_params", model.n_params())
    save_history(model, model_file)
    print(f"{name} search took {time.time() - t0:.0f} s", flush=True)


def best_params(name):
    """the selected hyperparameters of a finished search"""
    return HyperparameterSearch(BUILD[name], GRIDS[name]).best_from_csv(PROCESSED / f"search_{STEM[name]}.csv")


def fit_and_save(model, train, val, file, folder=PROCESSED):
    """fit one final model, save it and its learning curve"""
    t0 = time.time()
    model.fit(train, val)
    print(file, Metrics(val.y.numpy(), model.predict_proba(val)).summary())
    joblib.dump(model, folder / f"{file}.joblib")
    save_history(model, file, folder)
    line = f"{file} took {time.time() - t0:.0f} s"
    print(line, flush=True)
    return line


def train_cnn_seed(which, seed, x_tr, y_tr, x_va, y_va, params):
    """one CNN (which = window index) or the multi-view CNN (which = "mv") with another seed. Runs in its
    own worker process, the data comes in as numpy arrays so joblib can share them between the workers,
    idk if this makes sense but it works
    AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
    for: joblib Parallel to train the seeds in parallel, and limiting torch threads per worker
    """
    torch.set_num_threads(6)   # 20 workers share the 128 cores of the node
    train = GlitchDataset(torch.tensor(x_tr), y_tr)
    val = GlitchDataset(torch.tensor(x_va), y_va)
    if which == "mv":
        return fit_and_save(build_multiview(params, seed), train, val, f"multiview_seed{seed}", SEED_DIR)
    return fit_and_save(build_cnn(params, seed), train, val, f"cnn_{DURATIONS[which]}_seed{seed}", SEED_DIR)


def load_cnns(seed):
    """the four single-window CNNs and the multi-view CNN of one seed"""
    if seed == config.seed:
        folder, tag = PROCESSED, ""
    else:
        folder, tag = SEED_DIR, f"_seed{seed}"
    members = []
    for d in DURATIONS:
        members.append(joblib.load(folder / f"cnn_{d}{tag}.joblib"))
    return members, joblib.load(folder / f"multiview{tag}.joblib")


def score_seed(rows, name, seed, model, val, test, view=None):
    """validation and test scores of one model of one seed, appended to rows"""
    for split, d in [("val", val), ("test", test)]:
        m = Metrics(d.y.numpy(), model.predict_proba(member_data(d, view)))
        rows.append({"model": name, "seed": seed, "split": split, **m.summary()})


def save_spread(rows, file):
    """all seed runs, and their mean and standard deviation per model and split"""
    table = pd.DataFrame(rows)
    table.to_csv(PROCESSED / f"{file}.csv", index=False)
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "log_loss"]
    spread = table.groupby(["model", "split"])[cols].agg(["mean", "std"])
    spread.to_csv(PROCESSED / f"{file}_spread.csv")
    print(spread.round(3).to_string())


def save_fig(file):
    plt.savefig(RESULTS / f"{file}.png", dpi=150, bbox_inches="tight")
    plt.close()


# hyprparam searches
if RUN_LR:
    torch.set_num_threads(THREADS["lr"])
    run_search("lr", train_f, val_f)

if RUN_FFNN:
    torch.set_num_threads(THREADS["ffnn"])
    run_search("ffnn", train_f, val_f)

if RUN_TREES:
    # cross-check of our LR with sklearn's second-order solver on the same features and class weights
    sk_lr = SklearnClassifier(LogisticRegression(class_weight="balanced", max_iter=200), name="LR (sklearn)")
    sk_lr.fit(train_f, val_f)
    print("LR (sklearn)", Metrics(y_va, sk_lr.predict_proba(val_f)).summary(), "n_params", sk_lr.n_params())
    run_search("rf", train_f, val_f)

if RUN_GB:
    # HistGB uses OpenMP threads torch.set_num_threads does not "do" them
    # AI used: UiO GPT: Kimi K2.6 (Moonshot AI)
    # for: finding threadpoolctl to limit the OpenMP threads of HistGB
    with threadpool_limits(limits=THREADS["gb"], user_api="openmp"):
        run_search("gb", train_f, val_f)

if RUN_CNN_SEARCH:
    torch.set_num_threads(THREADS["cnn"])
    run_search("cnn", member_data(train_i, 1), member_data(val_i, 1))


# all CNNs use the best setting of the CNN search, read from its csv so the search can be from an earlier job
if RUN_CNN or RUN_MULTIVIEW or RUN_CNN_LONG or RUN_CNN_SEEDS:
    cnn_params = best_params("cnn")
    print("final CNNs use", cnn_params)
    torch.set_num_threads(THREADS["cnn"])

if RUN_CNN:
    for v, d in enumerate(DURATIONS):
        fit_and_save(build_cnn(cnn_params), member_data(train_i, v), member_data(val_i, v), f"cnn_{d}")

if RUN_CNN_LONG:
    # the CNNs are capped at 60 epochs, this checks whether 120 helps (it hardly does)
    fit_and_save(build_cnn(cnn_params, epochs=120), member_data(train_i, 1), member_data(val_i, 1), "cnn_1.0_long")

if RUN_MULTIVIEW:
    fit_and_save(build_multiview(cnn_params), train_i, val_i, "multiview")

if RUN_ENSEMBLES:
    torch.set_num_threads(THREADS["cnn"])
    members, _ = load_cnns(config.seed)
    vote = SoftVoting(members, views=[0, 1, 2, 3])
    print("soft voting", Metrics(y_va, vote.predict_proba(val_i)).summary())
    print(vote.error_correlation(val_i).round(3))

    stack = Stacking(members, views=[0, 1, 2, 3]).fit(train_i, val_i)
    print("stacking (in-sample on val)", Metrics(y_va, stack.predict_proba(val_i)).summary(), "n_params", stack.n_params())
    print("stacking (5-fold CV on val)", Metrics(y_va, stack.cv_predict_proba(val_i)).summary())
    joblib.dump(stack, PROCESSED / "stacking.joblib")


# seeds
if RUN_SEEDS:
    rows = []
    with threadpool_limits(limits=THREADS["gb"], user_api="openmp"):
        for seed in SEEDS:
            t0 = time.time()
            for name, label in [("lr", "LR"), ("ffnn", "FFNN"), ("rf", "RF"), ("gb", "HistGB")]:
                if name in ("lr", "ffnn"):
                    torch.set_num_threads(THREADS[name])
                model = BUILD[name](best_params(name), seed)
                model.fit(train_f, val_f)
                score_seed(rows, label, seed, model, val_f, test_f)
            print(f"seed {seed} took {time.time() - t0:.0f} s", flush=True)
    save_spread(rows, "seeds")

if RUN_CNN_SEEDS:
    # all 20 trainings in parallel
    x_tr, x_va = train_i.x.numpy(), val_i.x.numpy()
    y_tr = train_i.y.numpy()
    jobs = []
    for seed in SEEDS[1:]:
        jobs.append(delayed(train_cnn_seed)("mv", seed, x_tr, y_tr, x_va, y_va, cnn_params))
        for v in range(4):
            jobs.append(delayed(train_cnn_seed)(v, seed, x_tr[:, v:v + 1], y_tr, x_va[:, v:v + 1], y_va, cnn_params))
    for line in Parallel(n_jobs=len(jobs))(jobs):
        print(line, flush=True)

    # all seed scored together with the soft voting and stacking of its own four CNNs
    torch.set_num_threads(THREADS["cnn"])
    rows = []
    for seed in SEEDS:
        members, mv = load_cnns(seed)
        for v, d in enumerate(DURATIONS):
            score_seed(rows, f"CNN {d} s", seed, members[v], val_i, test_i, v)
        score_seed(rows, "MultiViewCNN", seed, mv, val_i, test_i)
        score_seed(rows, "softvoting", seed, SoftVoting(members, views=[0, 1, 2, 3]), val_i, test_i)
        score_seed(rows, "stacking", seed, Stacking(members, views=[0, 1, 2, 3]).fit(train_i, val_i), val_i, test_i)
        print(f"seed {seed} scored", flush=True)
    save_spread(rows, "seeds_cnn")


if RUN_TEST:
    torch.set_num_threads(THREADS["cnn"])
    members, mv = load_cnns(config.seed)
    test_models = [("LR", joblib.load(PROCESSED / f"lr{P}.joblib"), test_f),
                   ("FFNN", joblib.load(PROCESSED / f"ffnn{P}.joblib"), test_f),
                   ("RF", joblib.load(PROCESSED / f"rf{P}.joblib"), test_f),
                   ("HistGB", joblib.load(PROCESSED / f"gb{P}.joblib"), test_f)]
    for v, d in enumerate(DURATIONS):
        test_models.append((f"CNN {d} s", members[v], member_data(test_i, v)))
    test_models.append(("MultiViewCNN", mv, test_i))
    test_models.append(("softvoting", SoftVoting(members, views=[0, 1, 2, 3]), test_i))
    test_models.append(("stacking", joblib.load(PROCESSED / "stacking.joblib"), test_i))
    if (PROCESSED / "cnn_1.0_long.joblib").exists():
        test_models.append(("CNN 1.0 s long", joblib.load(PROCESSED / "cnn_1.0_long.joblib"), member_data(test_i, 1)))

    # scores per-class reports confusion matrices
    rows = []
    metrics = {}
    for name, model, test_data in test_models:
        m = Metrics(y_te, model.predict_proba(test_data), data.classes)
        metrics[name] = m
        rows.append({"model": name, **m.summary(), "n_params": model.n_params(), "train_time_s": TRAIN_TIME[name]})
        file_name = name.replace(" ", "_")
        m.per_class_report().to_csv(PROCESSED / f"per_class_{file_name}.csv")
        ax = m.plot_confusion_matrix()
        ax.set_title(f"{name} (test)")
        save_fig(f"confusion_{file_name}")
    table = pd.DataFrame(rows)
    table.to_csv(PROCESSED / "test_results.csv", index=False)
    print(table.round(3).to_string(index=False))
    t = table.set_index("model")

    #roc curves
    ax = metrics["MultiViewCNN"].plot_roc()
    ax.set_title("MultiViewCNN, one-vs-rest (test)")
    save_fig("roc_multiview_per_class")

    ax = None
    for name in ["LR", "FFNN", "RF", "HistGB", "MultiViewCNN", "stacking"]:
        ax = metrics[name].plot_roc(ax=ax, per_class=False, label=name)
    ax.set_title("micro-averaged ROC (test)")
    save_fig("roc_models")

    # per-class F1 and AUC, classes sorted by test support
    support = metrics["LR"].per_class_report()["support"].sort_values()
    f1, auc = {}, {}
    for name, m in metrics.items():
        f1[name] = m.per_class_report()["f1"]
        auc[name] = pd.Series(m.roc_auc()).drop("macro")
    f1 = pd.DataFrame(f1).loc[support.index]
    auc = pd.DataFrame(auc).loc[support.index]
    for values, label, file, vmin in [(f1, "F1 (test)", "per_class_f1", 0),
                                      (auc, "one-vs-rest AUC (test)", "per_class_auc", auc.values.min())]:
        values.to_csv(PROCESSED / f"{file}.csv")
        plot_class_heatmap(values, support, label, vmin)
        save_fig(file)

    # paired bootstrap over the test samples, every model against LR
    ref = "LR"
    preds = {}
    for name, m in metrics.items():
        preds[name] = m.y_pred
    boot = paired_bootstrap(y_te, preds, n=1000, seed=config.seed)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=True)
    y = np.arange(len(t))[::-1]   # first model on top
    for row, score in enumerate(boot):
        ci = bootstrap_intervals(boot[score], t[score], ref)
        ci.to_csv(PROCESSED / f"bootstrap_{score}.csv")
        print(ci.round(3).to_string())

        axes[row, 0].errorbar(ci[score], y, xerr=[ci[score] - ci["lo"], ci["hi"] - ci[score]], fmt="o", capsize=3)
        label = score.replace("_", " ").replace("macro f1", "macro-F1")
        axes[row, 0].set_xlabel(f"{label} (test)")
        axes[row, 1].errorbar(ci["diff"], y, xerr=[ci["diff"] - ci["diff_lo"], ci["diff_hi"] - ci["diff"]], fmt="o", capsize=3)
        axes[row, 1].axvline(0, color="k", ls=":", lw=1)
        axes[row, 1].set_xlabel(f"{label} minus {ref} (paired)")
        axes[row, 1].locator_params(axis="x", nbins=5)
        axes[row, 0].set_yticks(y, t.index)
    save_fig("bootstrap_ci")

    # McNemar: every model against LR and against stacking
    mc = mcnemar(y_te, preds, against=[ref, "stacking"])
    mc.to_csv(PROCESSED / "mcnemar.csv", index=False)
    print(mc.round(4).to_string(index=False))

    # cost against test macro-F1, mean and standard deviation over the seeds
    seeds = pd.concat([pd.read_csv(PROCESSED / "seeds.csv"), pd.read_csv(PROCESSED / "seeds_cnn.csv")])
    f1_seeds = seeds[seeds["split"] == "test"].groupby("model")["macro_f1"].agg(["mean", "std"])
    cost = t.join(f1_seeds, how="inner")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, col, xlabel in zip(axes, ["train_time_s", "n_params"], ["training time per fit [s]", "number of parameters"]):
        ax.errorbar(cost[col], cost["mean"], yerr=cost["std"], fmt="o", capsize=3)
        for name in cost.index:
            ax.annotate(name, (cost.loc[name, col], cost.loc[name, "mean"]), textcoords="offset points",
                        xytext=(-6, 5) if name == "RF" else (5, 5), ha="right" if name == "RF" else "left", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(f"macro-F1 (test), mean $\\pm$ std over {len(SEEDS)} seeds")
    save_fig("cost_vs_macro_f1")

    # reliability: fraction correct against the confidence of the prediction
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for name in ["LR", "FFNN", "RF", "HistGB", "MultiViewCNN", "stacking"]:
        x, frac = metrics[name].reliability(bins, min_count=10)   # bins with fewer samples say nothing
        ax.plot(x, frac, "o-", label=name)
    ax.set_xlabel("confidence (largest predicted probability)")
    ax.set_ylabel("fraction correct")
    ax.set_title("reliability (test)")
    ax.legend(**legend_style)
    save_fig("reliability")

    # misclassified test samples of the multi-view CNN, shown in the 1 s window
    m = metrics["MultiViewCNN"]
    wrong = np.where(m.y_pred != m.y_true)[0]
    picks = np.random.default_rng(config.seed).choice(wrong, size=12, replace=False)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    for ax, n in zip(axes.ravel(), picks):
        ax.imshow(test_i.x[n, 1], cmap="gray", aspect="auto")
        ax.set_title(f"true: {data.classes[m.y_true[n]]}\npred: {data.classes[m.y_pred[n]]}", fontsize=9)
        ax.axis("off")
    save_fig("misclassified_multiview")

    # random forest feature importances, back on the pooled image grid
    rf = joblib.load(PROCESSED / f"rf{P}.joblib")
    height = test_i.x.shape[2] // config.pool
    width = test_i.x.shape[3] // config.pool
    imp = rf.estimator.feature_importances_.reshape(len(DURATIONS), height, width)
    fig, axes = plt.subplots(1, len(DURATIONS), figsize=(14, 3))
    for v, ax in enumerate(axes):
        im = ax.imshow(imp[v], cmap="magma", vmin=0, vmax=imp.max(), aspect="auto")
        ax.set_title(f"{DURATIONS[v]} s")
        ax.axis("off")
    fig.colorbar(im, ax=axes, label="impurity importance")
    save_fig("rf_importance")

    # output of the first conv block of the 1 s CNN for one test image
    cnn = members[1].network.eval()
    x = test_i.x[picks[0]:picks[0] + 1, 1:2]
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
    save_fig("cnn_feature_maps")

    # error correlation between the four single-window CNNs (validation set)
    rho = SoftVoting(members, views=[0, 1, 2, 3]).error_correlation(val_i)
    labels = []
    for d in DURATIONS:
        labels.append(f"{d} s")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(rho, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.grid(False)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, label="error correlation")
    save_fig("error_correlation")


if RUN_PLOTS:
    # class balance after the blank samples are removed, per split
    counts = {}
    for s in ("train", "validation", "test"):
        counts[s] = np.bincount(data.split(s)[1], minlength=N_CLASSES)
    counts = pd.DataFrame(counts, index=data.classes).sort_values("train")
    ax = counts.plot.barh(figsize=(8, 10), logx=True)
    ax.set_xlabel("number of samples")
    ax.legend(**legend_style)
    save_fig("class_balance")

    # one training example per class, 1 s window, before standardisation
    images, labels = data.split("train")
    fig, axes = plt.subplots(4, 6, figsize=(14, 9))
    axes = axes.ravel()
    for k, cls in enumerate(data.classes):
        n = np.where(labels == k)[0][0]
        axes[k].imshow(images[n, 1], cmap="gray", aspect="auto")
        axes[k].set_title(cls, fontsize=9)
    for ax in axes:
        ax.axis("off")
    save_fig("examples_per_class")

    # LR search as curves, one line per weight decay
    # (for lr <= 1e-3 they lie on top of each other, weight decay this small does nothing)
    lr_search = pd.read_csv(PROCESSED / f"search_lr{P}.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (wd, group) in enumerate(lr_search.groupby("weight_decay")):
        ax.plot(group["lr"], group["macro_f1"], marker=markers[i % len(markers)], label=f"$\\lambda$ = {wd:g}")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("validation macro-F1")
    ax.legend(**legend_style)
    save_fig(f"search_lr{P}")

    # search heat maps, the values not shown on the axes are maximised over
    heatmaps = [(f"ffnn{P}", "activation", "hidden", {"lr": 1e-4, "weight_decay": 0.0}),
                (f"ffnn{P}", "activation", "hidden", {"lr": 1e-3, "weight_decay": 0.0}),
                (f"rf{P}", "max_features", "min_samples_leaf", {}),
                (f"gb{P}", "learning_rate", "max_depth", {}),
                ("cnn", "lr", "weight_decay", {}),
                ("cnn", "channels", "dropout", {"lr": 1e-3, "weight_decay": 1e-4})]
    names = {"lr": "learning rate", "weight_decay": "weight decay", "hidden": "hidden layers",
             "activation": "activation", "max_features": "max features", "min_samples_leaf": "min samples per leaf",
             "learning_rate": "learning rate", "max_depth": "max depth", "channels": "channels", "dropout": "dropout"}
    models = {f"ffnn{P}": "FFNN", f"rf{P}": "RF", f"gb{P}": "HistGB", "cnn": "CNN 1.0 s"}
    for name, row, col, fixed in heatmaps:
        search = HyperparameterSearch(None, {})
        search.results = pd.read_csv(PROCESSED / f"search_{name}.csv").to_dict("records")
        ax = search.plot_heatmap(row, col, fixed=fixed)
        ax.set_xlabel(names[col])
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        ax.set_ylabel(names[row])
        tag = ""
        for k, v in fixed.items():
            tag += f"_{k}{v}"
        title = models[name]
        if fixed:
            title += ", " + ", ".join(f"{names[k]} {v:g}" for k, v in fixed.items())
        ax.set_title(title)
        save_fig(f"heatmap_{name}{tag}")

    # learning curves
    ax = None
    for file, label in [(f"lr{P}", "LR"), (f"ffnn{P}", "FFNN"), ("multiview", "MultiViewCNN")]:
        ax = joblib.load(PROCESSED / f"{file}.joblib").trainer.plot_history(ax=ax, label=label)
    save_fig("history_lr_ffnn_multiview")

    ax = None
    for d in DURATIONS:
        ax = joblib.load(PROCESSED / f"cnn_{d}.joblib").trainer.plot_history(ax=ax, label=f"CNN {d} s")
    save_fig("history_cnn")

    if (PROCESSED / "cnn_1.0_long.joblib").exists():
        ax = joblib.load(PROCESSED / "cnn_1.0_long.joblib").trainer.plot_history(label="CNN 1.0 s")
        ax.axvline(60, color="k", ls=":", lw=1)
        ax.set_title("CNN 1.0 s")
        save_fig("history_cnn_long")
