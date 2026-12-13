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
from sklearn.metrics import f1_score
import numpy as np
import torch
from threadpoolctl import threadpool_limits

import time
from pathlib import Path

from plot_style import plot_style, legend_style, markers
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
RUN_CNN_LONG = False
RUN_ENSEMBLES = False
RUN_SEEDS = False   # the flat models refitted with other seeds at their selected hyperparameters
RUN_CNN_SEEDS = False   # the CNNs and multi-view CNN with other seeds (in parallel), then scored with the ensembles
RUN_TEST = True
RUN_REMOVED = False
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

    # weight decay up to 1e-3 changed nothing (Adam rescales the small L2 term away), so the grid goes up to 1
    search = HyperparameterSearch(build, {"lr": [1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
                                          "weight_decay": [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]})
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
if RUN_CNN or RUN_MULTIVIEW or RUN_CNN_LONG or RUN_CNN_SEEDS:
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


if RUN_CNN_LONG:
    # The CNNs training ot capped at the defined epochs, we tested for 120
    # results were approximatly the same for 60 epochs
    torch.set_num_threads(THREADS["cnn"])
    t_long_0 = time.time()
    set_seed(config.seed)
    net = CNN(in_channels=1, channels=cnn_params["channels"], dropout=cnn_params["dropout"])
    cnn = TorchClassifier(net, Trainer(replace(cnn_config, epochs=120), class_weights=w), name="CNN 1.0 long")
    cnn.fit(member_data(train_i, 1), member_data(val_i, 1))
    print(cnn.name, Metrics(y_va, cnn.predict_proba(member_data(val_i, 1))).summary())
    joblib.dump(cnn, PROCESSED / "cnn_1.0_long.joblib")
    pd.DataFrame(cnn.trainer.history).to_csv(PROCESSED / "history_cnn_1.0_long.csv", index=False)
    print(f"cnn long took: {time.time()-t_long_0:.0f} s")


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
    print("stacking (in-sample on val)", Metrics(y_va, stack.predict_proba(val_i)).summary(), "n_params", stack.n_params())
    print("stacking (5-fold CV on val)", Metrics(y_va, stack.cv_predict_proba(val_i)).summary())
    joblib.dump(stack, PROCESSED / "stacking.joblib")


if RUN_SEEDS:
    # the flat models refitted at their selected hyperparameters with different seeds (initial weights and
    # batch order for LR/FFNN, bootstrap and feature draws for RF, the internal early stopping split for HistGB),
    # the spread over seeds is the part of the uncertainty that comes from training, not from the test sample
    import ast
    seeds = [2026, 1, 2, 3, 4]   # 2026 is the seed of the reported models

    def best(name):
        """the row of a search csv with the highest validation macro-F1"""
        rows = pd.read_csv(PROCESSED / f"search_{name}.csv")
        return rows.loc[rows["macro_f1"].idxmax()]

    def depth(v):
        """max_depth is NaN in the csv when it was None"""
        if pd.isna(v):
            return None
        return int(v)

    b_lr, b_ffnn, b_rf, b_gb = best(f"lr{P}"), best(f"ffnn{P}"), best(f"rf{P}"), best(f"gb{P}")
    max_features = b_rf["max_features"]
    if max_features != "sqrt":
        max_features = float(max_features)
    gb_limit = threadpool_limits(limits=THREADS["gb"], user_api="openmp")

    def build_seeded(name, seed):
        """one of the four flat models at its selected hyperparameters, built after seeding, the torch weights are drawn when the network is created"""
        set_seed(seed)
        if name == "LR":
            cfg = replace(config, seed=seed, lr=float(b_lr["lr"]), weight_decay=float(b_lr["weight_decay"]))
            return TorchClassifier(LogisticRegressionNet(train_f.x.shape[1]), Trainer(cfg, class_weights=w), name="LR")
        if name == "FFNN":
            cfg = replace(config, seed=seed, lr=float(b_ffnn["lr"]), weight_decay=float(b_ffnn["weight_decay"]))
            net = FFNN(train_f.x.shape[1], hidden=ast.literal_eval(b_ffnn["hidden"]),
                       activation=b_ffnn["activation"], n_classes=N_CLASSES)
            return TorchClassifier(net, Trainer(cfg, class_weights=w), name="FFNN")
        if name == "RF":
            est = RandomForestClassifier(n_estimators=int(b_rf["n_estimators"]), max_depth=depth(b_rf["max_depth"]),
                                         max_features=max_features, min_samples_leaf=int(b_rf["min_samples_leaf"]),
                                         class_weight="balanced", n_jobs=THREADS["rf"], random_state=seed)
            return SklearnClassifier(est, name="RF")
        est = HistGradientBoostingClassifier(learning_rate=float(b_gb["learning_rate"]), max_depth=depth(b_gb["max_depth"]),
                                             max_iter=200, early_stopping=True, l2_regularization=1.0,
                                             random_state=seed, class_weight="balanced")
        return SklearnClassifier(est, name="HistGB")

    rows = []
    for seed in seeds:
        t_seed_0 = time.time()
        for name in ["LR", "FFNN", "RF", "HistGB"]:
            if name in ("LR", "FFNN"):
                torch.set_num_threads(THREADS[name.lower()])
            model = build_seeded(name, seed)
            model.fit(train_f, val_f)
            for split, d in [("val", val_f), ("test", test_f)]:
                m = Metrics(d.y.numpy(), model.predict_proba(d))
                rows.append({"model": name, "seed": seed, "split": split, **m.summary()})
        print(f"seed {seed} took {time.time() - t_seed_0:.0f} s", flush=True)
    gb_limit.restore_original_limits()

    seed_table = pd.DataFrame(rows)
    seed_table.to_csv(PROCESSED / "seeds.csv", index=False)
    # mean and standard deviation over the seeds, to set next to the bootstrap intervals from the test sample
    spread = seed_table.groupby(["model", "split"])[["accuracy", "balanced_accuracy", "macro_f1", "log_loss"]].agg(["mean", "std"])
    spread.to_csv(PROCESSED / "seeds_spread.csv")
    print(spread.round(3).to_string())


SEED_DIR = PROCESSED / "seeds"
CNN_SEEDS = [2026, 1, 2, 3, 4]   # 2026 are the reported models, the others are trained by RUN_CNN_SEEDS


def train_cnn_seed(which, seed, x_tr, y_tr, x_va, y_va, w, cnn_params, cnn_config, out_dir):
    """One CNN (which = window index) or the multi-view CNN (which = "mv") with another seed, the same
    settings as the reported model. Runs in its own worker process, so the data comes in as numpy arrays."""
    torch.set_num_threads(6)   # 20 workers share the 128 cores of the node
    t0 = time.time()
    train = GlitchDataset(torch.tensor(x_tr), y_tr)
    val = GlitchDataset(torch.tensor(x_va), y_va)
    set_seed(seed)
    if which == "mv":
        net = MultiViewCNN(n_views=4, channels=cnn_params["channels"], dropout=cnn_params["dropout"])
        file = f"multiview_seed{seed}"
    else:
        net = CNN(in_channels=1, channels=cnn_params["channels"], dropout=cnn_params["dropout"])
        file = f"cnn_{DURATIONS[which]}_seed{seed}"
    model = TorchClassifier(net, Trainer(replace(cnn_config, seed=seed), class_weights=w), name=file)
    model.fit(train, val)
    joblib.dump(model, out_dir / f"{file}.joblib")
    pd.DataFrame(model.trainer.history).to_csv(out_dir / f"history_{file}.csv", index=False)
    return f"{file} took {time.time() - t0:.0f} s"


if RUN_CNN_SEEDS:
    # the four CNNs and the multi-view CNN refitted with the other seeds (initial weights, dropout masks,
    # batch order), all trainings in parallel, then every seed is scored together with its ensembles
    from joblib import Parallel, delayed
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    x_tr, x_va = train_i.x.numpy(), val_i.x.numpy()
    y_tr, y_va_np = train_i.y.numpy(), val_i.y.numpy()
    jobs = []
    for seed in CNN_SEEDS[1:]:
        jobs.append(delayed(train_cnn_seed)("mv", seed, x_tr, y_tr, x_va, y_va_np, w, cnn_params, cnn_config, SEED_DIR))
        for v in range(4):
            jobs.append(delayed(train_cnn_seed)(v, seed, x_tr[:, v:v + 1], y_tr, x_va[:, v:v + 1], y_va_np,
                                                w, cnn_params, cnn_config, SEED_DIR))
    for line in Parallel(n_jobs=len(jobs))(jobs):
        print(line, flush=True)

    # the four CNNs, the multi-view CNN, soft voting and stacking of every seed on val and test,
    # the ensembles of a seed are built from that seed's four CNNs
    torch.set_num_threads(THREADS["cnn"])
    rows = []
    for seed in CNN_SEEDS:
        members, models = [], []
        for v in range(4):
            if seed == 2026:
                cnn = joblib.load(PROCESSED / f"cnn_{DURATIONS[v]}.joblib")
            else:
                cnn = joblib.load(SEED_DIR / f"cnn_{DURATIONS[v]}_seed{seed}.joblib")
            members.append(cnn)
            models.append((f"CNN {DURATIONS[v]} s", cnn, v))
        if seed == 2026:
            mv = joblib.load(PROCESSED / "multiview.joblib")
        else:
            mv = joblib.load(SEED_DIR / f"multiview_seed{seed}.joblib")
        models.append(("MultiViewCNN", mv, None))
        models.append(("softvoting", SoftVoting(members, views=[0, 1, 2, 3]), None))
        models.append(("stacking", Stacking(members, views=[0, 1, 2, 3]).fit(train_i, val_i), None))

        for name, model, v in models:
            for split, d in [("val", val_i), ("test", test_i)]:
                m = Metrics(d.y.numpy(), model.predict_proba(member_data(d, v)))
                rows.append({"model": name, "seed": seed, "split": split, **m.summary()})
        print(f"seed {seed} scored", flush=True)

    seed_table = pd.DataFrame(rows)
    seed_table.to_csv(PROCESSED / "seeds_cnn.csv", index=False)
    spread = seed_table.groupby(["model", "split"])[["accuracy", "balanced_accuracy", "macro_f1", "log_loss"]].agg(["mean", "std"])
    spread.to_csv(PROCESSED / "seeds_cnn_spread.csv")
    print(spread.round(3).to_string())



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
    if (PROCESSED / "cnn_1.0_long.joblib").exists():
        test_models.append(("CNN 1.0 s long", joblib.load(PROCESSED / "cnn_1.0_long.joblib"), member_data(test_i, 1)))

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

    # seconds per fit on the node took lines in data/run.log divided by the number of fits in that search
    # (LR 358 s / 25, FFNN 1568 s / 64, RF 293 s / 16, HistGB 812 s / 4, the four CNNs 9450 s / 4, multi-view 7275 s),
    # threads: LR, FFNN, HistGB 8, RF 64, CNNs 16. The ensembles cost the four CNNs, the meta-model takes seconds
    train_time = {"LR": 358 / 25, "FFNN": 1568 / 64, "RF": 293 / 16, "HistGB": 812 / 4,
                  "MultiViewCNN": 7275, "softvoting": 9450, "stacking": 9450,
                  "CNN 1.0 s long": 4928} # on stjerene24 ikke owl31
    for d in DURATIONS:
        train_time[f"CNN {d} s"] = 9450 / 4

    table = pd.DataFrame(rows)
    table["train_time_s"] = table["model"].map(train_time)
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


    support = metrics["LR"].per_class_report()["support"].sort_values()

    # since its repeated so much we define it as a func
    def class_heatmap(values, label, file, vmin):
        values = values.loc[support.index]
        values.to_csv(PROCESSED / f"{file}.csv")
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
                if (v - vmin) / (1 - vmin) > 0.6:
                    color = "black"
                else:
                    color = "white"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=color)
        fig.colorbar(im, ax=ax, label=label)
        plt.savefig(RESULTS / f"{file}.png", dpi=150, bbox_inches="tight")
        plt.close()

    f1 = {}
    auc = {}
    for name, m in metrics.items():
        f1[name] = m.per_class_report()["f1"]
        auc[name] = pd.Series(m.roc_auc()).drop("macro")
    class_heatmap(pd.DataFrame(f1), "F1 (test)", "per_class_f1", vmin=0)
    auc = pd.DataFrame(auc)
    class_heatmap(auc, "one-vs-rest AUC (test)", "per_class_auc", vmin=auc.values.min())


    ref = "LR"
    rng_boot = np.random.default_rng(config.seed)

    def balanced_acc(y, pred):
        """mean recall over the classes present in y (same as Metrics.balanced_accuracy)"""
        recalls = []
        for k in np.unique(y):
            recalls.append(np.mean(pred[y == k] == k))
        return np.mean(recalls)

    boot = {"macro_f1": {}, "balanced_accuracy": {}}
    for score in boot:
        for name in metrics:
            boot[score][name] = []
    for b in range(1000):
        idx = rng_boot.integers(0, len(y_te), len(y_te))
        y_b = y_te[idx]
        present = np.unique(y_b)   # a rare class can drop out of a resample, only score the classes present
        for name, m in metrics.items():
            p_b = m.y_pred[idx]
            boot["macro_f1"][name].append(f1_score(y_b, p_b, labels=present, average="macro", zero_division=0))
            boot["balanced_accuracy"][name].append(balanced_acc(y_b, p_b))

    t = table.set_index("model")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharey=True)
    y = np.arange(len(t))[::-1]   # first model on top
    for row, score in enumerate(boot):
        b = pd.DataFrame(boot[score])
        diff = b.sub(b[ref], axis=0)
        ci = pd.DataFrame({score: t[score], "lo": b.quantile(0.025), "hi": b.quantile(0.975),
                           "diff": t[score] - t.loc[ref, score],
                           "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975)})
        ci.to_csv(PROCESSED / f"bootstrap_{score}.csv")
        print(ci.round(3).to_string())

        axes[row, 0].errorbar(ci[score], y, xerr=[ci[score] - ci["lo"], ci["hi"] - ci[score]], fmt="o", capsize=3)
        axes[row, 0].set_xlabel(f"{score} (test)")
        axes[row, 1].errorbar(ci["diff"], y, xerr=[ci["diff"] - ci["diff_lo"], ci["diff_hi"] - ci["diff"]], fmt="o", capsize=3)
        axes[row, 1].axvline(0, color="k", ls=":", lw=1)
        axes[row, 1].set_xlabel(f"{score} minus {ref} (paired)")
        axes[row, 1].locator_params(axis="x", nbins=5)
        axes[row, 0].set_yticks(y, t.index)
    plt.savefig(RESULTS / "bootstrap_ci.png", dpi=150, bbox_inches="tight")
    plt.close()


    from scipy.stats import binomtest
    mc_rows = []
    for other in [ref, "stacking"]:
        right_other = metrics[other].y_pred == y_te
        for name, m in metrics.items():
            if name == other:
                continue
            right = m.y_pred == y_te
            only_model = int((right & ~right_other).sum())
            only_other = int((~right & right_other).sum())
            p = binomtest(only_model, only_model + only_other).pvalue
            mc_rows.append({"model": name, "against": other, "only_model_right": only_model,
                            "only_other_right": only_other, "p_value": p})
    mcnemar = pd.DataFrame(mc_rows)
    mcnemar.to_csv(PROCESSED / "mcnemar.csv", index=False)
    print(mcnemar.round(4).to_string(index=False))


    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, col, xlabel in zip(axes, ["train_time_s", "n_params"], ["training time per fit [s]", "number of parameters"]):
        ax.scatter(t[col], t["macro_f1"])
        for name in t.index:
            ax.annotate(name, (t.loc[name, col], t.loc[name, "macro_f1"]), textcoords="offset points", xytext=(5, 5), fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("macro-F1 (test)")
    plt.savefig(RESULTS / "cost_vs_macro_f1.png", dpi=150, bbox_inches="tight")
    plt.close()

    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for name in ["LR", "FFNN", "RF", "HistGB", "MultiViewCNN", "stacking"]:
        m = metrics[name]
        conf = m.proba.max(axis=1)
        correct = m.y_pred == m.y_true
        which = np.digitize(conf, bins[1:-1])
        x, frac = [], []
        for b in range(len(bins) - 1):
            if (which == b).sum() >= 10:   # skip bins with too few samples to say anything
                x.append(conf[which == b].mean())
                frac.append(correct[which == b].mean())
        ax.plot(x, frac, "o-", label=name)
    ax.set_xlabel("confidence (largest predicted probability)")
    ax.set_ylabel("fraction correct")
    ax.set_title("reliability (test)")
    ax.legend(**legend_style)
    plt.savefig(RESULTS / "reliability.png", dpi=150, bbox_inches="tight")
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

    # class balance after the blank samples are removed, per split
    counts = {}
    for s in ("train", "validation", "test"):
        counts[s] = np.bincount(data.split(s)[1], minlength=N_CLASSES)
    counts = pd.DataFrame(counts, index=data.classes).sort_values("train")
    ax = counts.plot.barh(figsize=(8, 10), logx=True)
    ax.set_xlabel("number of samples")
    ax.legend(**legend_style)
    plt.savefig(RESULTS / "class_balance.png", dpi=150, bbox_inches="tight")
    plt.close()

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
    plt.savefig(RESULTS / "examples_per_class.png", dpi=150, bbox_inches="tight")
    plt.close()

    # LR search as curves instead of a heat map, one line per weight decay
    # (for lr <= 1e-3 they lie on top of each other, weight decay this small does nothing)
    lr_search = pd.read_csv(PROCESSED / f"search_lr{P}.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (wd, group) in enumerate(lr_search.groupby("weight_decay")):
        ax.plot(group["lr"], group["macro_f1"], marker=markers[i % len(markers)], label=f"$\\lambda$ = {wd:g}")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("validation macro-F1")
    ax.legend(**legend_style)
    plt.savefig(RESULTS / f"search_lr{P}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # heat maps, the values not shown on the axes are maximised over
    heatmaps = [(f"ffnn{P}", "activation", "hidden", {"lr": 1e-4, "weight_decay": 0.0}),
                (f"ffnn{P}", "activation", "hidden", {"lr": 1e-3, "weight_decay": 0.0}),
                (f"rf{P}", "max_features", "min_samples_leaf", {}),
                (f"gb{P}", "learning_rate", "max_depth", {}),
                ("cnn", "lr", "weight_decay", {}),
                ("cnn", "channels", "dropout", {"lr": 1e-3, "weight_decay": 1e-4})]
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
    for name, label in [(f"lr{P}", "LR"), (f"ffnn{P}", "FFNN"), ("multiview", "MultiViewCNN")]:
        ax = joblib.load(PROCESSED / f"{name}.joblib").trainer.plot_history(ax=ax, label=label)
    plt.savefig(RESULTS / "history_lr_ffnn_multiview.png", dpi=150, bbox_inches="tight")
    plt.close()

    ax = None
    for d in DURATIONS:
        ax = joblib.load(PROCESSED / f"cnn_{d}.joblib").trainer.plot_history(ax=ax, label=f"CNN {d} s")
    plt.savefig(RESULTS / "history_cnn.png", dpi=150, bbox_inches="tight")
    plt.close()

    if (PROCESSED / "cnn_1.0_long.joblib").exists():
        ax = joblib.load(PROCESSED / "cnn_1.0_long.joblib").trainer.plot_history(label="CNN 1.0 s")
        ax.axvline(60, color="k", ls=":", lw=1)
        ax.set_title("CNN 1.0 s")
        plt.savefig(RESULTS / "history_cnn_long.png", dpi=150, bbox_inches="tight")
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
[ 229   59   41 1267   41  220  195  496  360  435  315   97   55   13
  314  184  306  237   73  284   29  207]
tensor([ 1.0832,  4.2042,  6.0499,  0.1958,  6.0499,  1.1275,  1.2720,  0.5001,
         0.6890,  0.5702,  0.7874,  2.5572,  4.5099, 19.0804,  0.7900,  1.3481,
         0.8106,  1.0466,  3.3979,  0.8734,  8.5533,  1.1983])
       model  accuracy  accuracy_se  balanced_accuracy  macro_f1  roc_auc_macro  log_loss  n_params  train_time_s
          LR     0.913        0.008              0.832     0.824          0.978     0.366    129382        14.320
        FFNN     0.930        0.008              0.868     0.872          0.995     0.236   1541270        24.500
          RF     0.920        0.008              0.870     0.854          0.996     0.521     87702        18.312
      HistGB     0.929        0.008              0.841     0.857          0.994     0.255     55498       203.000
   CNN 0.5 s     0.882        0.009              0.898     0.831          0.990     0.478     95734      2362.500
   CNN 1.0 s     0.920        0.008              0.923     0.870          0.995     0.329     95734      2362.500
   CNN 2.0 s     0.916        0.008              0.904     0.842          0.994     0.334     95734      2362.500
   CNN 4.0 s     0.905        0.009              0.902     0.861          0.993     0.391     95734      2362.500
MultiViewCNN     0.928        0.008              0.936     0.874          0.998     0.267    382870      7275.000
  softvoting     0.931        0.007              0.930     0.881          0.995     0.338    382936      9450.000
    stacking     0.945        0.007              0.939     0.916          0.998     0.231    384894      9450.000

              macro_f1     lo     hi   diff  diff_lo  diff_hi
LR               0.824  0.777  0.860  0.000    0.000    0.000
FFNN             0.872  0.819  0.905  0.048    0.018    0.075
RF               0.854  0.816  0.885  0.030   -0.021    0.080
HistGB           0.857  0.801  0.891  0.032   -0.007    0.066
CNN 0.5 s        0.831  0.800  0.866  0.006   -0.035    0.056
CNN 1.0 s        0.870  0.842  0.906  0.046    0.005    0.091
CNN 2.0 s        0.842  0.807  0.880  0.018   -0.030    0.068
CNN 4.0 s        0.861  0.827  0.887  0.037   -0.006    0.086
MultiViewCNN     0.874  0.848  0.910  0.050    0.010    0.098
softvoting       0.881  0.854  0.915  0.057    0.016    0.107
stacking         0.916  0.885  0.944  0.092    0.049    0.142

              balanced_accuracy     lo     hi   diff  diff_lo  diff_hi
LR                        0.832  0.792  0.873  0.000    0.000    0.000
FFNN                      0.868  0.826  0.910  0.036    0.011    0.064
RF                        0.870  0.843  0.897  0.038   -0.010    0.082
HistGB                    0.841  0.800  0.886  0.009   -0.019    0.039
CNN 0.5 s                 0.898  0.875  0.917  0.066    0.017    0.110
CNN 1.0 s                 0.923  0.898  0.944  0.091    0.044    0.134
CNN 2.0 s                 0.904  0.877  0.928  0.072    0.022    0.119
CNN 4.0 s                 0.902  0.874  0.923  0.069    0.023    0.113
MultiViewCNN              0.936  0.917  0.953  0.104    0.060    0.146
softvoting                0.930  0.909  0.949  0.098    0.050    0.142
stacking                  0.939  0.914  0.958  0.106    0.062    0.150
       model  against  only_model_right  only_other_right  p_value
        FFNN       LR                32                12   0.0037
          RF       LR                44                35   0.3682
      HistGB       LR                51                32   0.0475
   CNN 0.5 s       LR                54                89   0.0043
   CNN 1.0 s       LR                58                49   0.4394
   CNN 2.0 s       LR                58                54   0.7770
   CNN 4.0 s       LR                58                67   0.4744
MultiViewCNN       LR                64                46   0.1046
  softvoting       LR                61                40   0.0460
    stacking       LR                70                33   0.0003
          LR stacking                33                70   0.0003
        FFNN stacking                38                55   0.0966
          RF stacking                37                65   0.0072
      HistGB stacking                40                58   0.0854
   CNN 0.5 s stacking                14                86   0.0000
   CNN 1.0 s stacking                14                42   0.0002
   CNN 2.0 s stacking                16                49   0.0001
   CNN 4.0 s stacking                16                62   0.0000



# test how including the removed samples change the results
        Accuracy and macro-F1
model	       trained filtered/   trained filtered/      trained with fucked/    trained with fucked/
                tested filtered  tested with fucked      tested with fucked	        tested filtered
                   (current)        (canonical test)
stacking	    0.945 / 0.916	    0.927 / 0.893	        0.931 / 0.891	    0.946 / 0.916
MultiViewCNN	0.928 / 0.874	    0.913 / 0.864	        0.931 / 0.888	    0.934 / 0.900
FFNN	        0.930 / 0.872	    0.913 / 0.844	        0.931 / 0.866	    0.933 / 0.878
CNN 1.0 s	    0.920 / 0.870	    0.905 / 0.860	        0.899 / 0.814	    0.901 / 0.814
LR	            0.913 / 0.824	    0.897 / 0.803	        0.906 / 0.813	    0.908 / 0.822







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