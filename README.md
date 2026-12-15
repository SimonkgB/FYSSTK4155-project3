# FYS-STK4155 Project 3, Path B: classifying LIGO glitches with Gravity Spy

**Group members:** Arian Farhanieh and Simon Berg

We classify transient noise "glitches" in the LIGO detectors from the time-frequency spectrograms in the Gravity Spy training set v1.0 (22 classes, four time windows of 0.5, 1, 2 and 4 s per event). We compare these models:

- logistic regression (the baseline)
- a feed-forward neural network
- a random forest
- histogram gradient boosting
- one CNN per time window, and a multi-view CNN over all four windows
- soft voting and stacking of the four single-window CNNs

Hyperparameters are chosen by grid search on the validation split, and the test split is used once at the end. The report is in `report.pdf`.

## Installation

We used Python 3.14. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Keep scikit-learn at 1.8.0: in 1.9, gradient boosting with class weights is extremely slow.

## Data

Download the Gravity Spy training set v1.0 from Zenodo, <https://zenodo.org/records/1486046> (CC BY 4.0), and place the two files here:

```
data/raw/trainingsetv1d1.h5
data/raw/trainingset_v1d1_metadata.csv
```

## How to run

Run from the repository root, since the paths are relative to it:

```bash
python3 code/main.py
```

`main.py` is split into stages, each switched on by a `RUN_*` flag at the top of the file. By default only `RUN_TEST` and `RUN_PLOTS` are on, they need the trained models. On a fresh clone, switch the stages on in this order:

1. `RUN_LR`, `RUN_FFNN`, `RUN_TREES`, `RUN_GB`, `RUN_CNN_SEARCH`: the grid searches (`RUN_TREES` is the random forest search and a cross-check with scikit-learn's logistic regression)
2. `RUN_CNN`, `RUN_MULTIVIEW`: the four single-window CNNs and the multi-view CNN at the selected setting
3. `RUN_ENSEMBLES`: soft voting and stacking
4. `RUN_SEEDS`, `RUN_CNN_SEEDS`: all models refitted with seeds 1-4, for the spread over seeds
5. `RUN_TEST`, `RUN_PLOTS`: test-set evaluation, tables and figures

Every stage saves its output, and later stages load it: models (`.joblib`) and tables (`.csv`) go to `data/processed/`, figures to `results/`.

## Files

| File | Contents |
|---|---|
| `code/main.py` | The pipeline: hyperparameter grids, training, test evaluation, and the figures and tables of the report |
| `code/config.py` | Settings (data paths, seed, windows, pooling, batch size, epochs, learning rate, weight decay) and seeding |
| `code/GravitySpyLoader.py` | Reads the HDF5 file, removes blank events, standardises, builds the datasets and the class weights |
| `code/transforms.py` | Standardisation, and average pooling with flattening for the flat models |
| `code/Networks.py` | PyTorch models: logistic regression, feed-forward network, CNN and multi-view CNN |
| `code/classifier.py` | Training loop with early stopping, and wrappers that give PyTorch and scikit-learn models the same interface |
| `code/ensamble.py` | Soft voting, stacking, and the error correlation between ensemble members |
| `code/evaluation.py` | Metrics, confusion matrix, ROC and reliability plots, paired bootstrap, McNemar test, and the grid search |
| `code/plot_style.py` | Plot style |
| `requirements.txt` | Python packages with versions |
| `dataset_proposal.md` | Our data set proposal |
| `Report.pdf` | The project's report |

## Data and software

- M. Zevin et al., *Class. Quantum Grav.* 34, 064003 (2017); S. Bahaadini et al., *Information Sciences* 444, 172 (2018). Data: <https://zenodo.org/records/1486046>.
- PyTorch, scikit-learn, NumPy, pandas, SciPy, Matplotlib, h5py, joblib.

The use of LLMs is declared in the report and in comments in the code.,