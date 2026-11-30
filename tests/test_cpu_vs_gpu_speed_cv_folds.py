# Times CPU against GPU on the shape the cross validation folds actually use, a few thousand rows
# and a couple of hundred columns. test_cpu_vs_gpu_speed.py times the full 15,000 column frame,
# which is a different regime and says nothing useful about how long script 12 takes.
# Run it from /workspace with: python tests/test_cpu_vs_gpu_speed_cv_folds.py

from concurrent.futures import ThreadPoolExecutor
import gc
import time

import fastparquet as fp
import numpy as np
import pandas as pd
import xgboost as xgb

from mma_functions.cleaning import standard_data_filter
from mma_functions.dataset import flag_cv_folds, flag_train_test_oot, prep_data_for_model_training, standard_feature_removal
from mma_functions.modelling import create_dmatrix
from mma_functions.config import config, model_hyper_params

# How many features to keep, before the fighter1/fighter2 versions are added. Set it to whatever
# script 12 is being run with
num_of_features = 171

# Number of bins and threads to time with. Both worth varying to see what they cost
max_bin = 180
nthread = 3

# The low learning rates train far more rounds before early stopping, so they are where the search
# spends most of its time. Worth timing both ends
learning_rates = [0.02, 0.001]

# Read in the data for training
data = fp.ParquetFile("./data/final_dataset/final_dataset.parquet").to_pandas()

# Re-flag rather than trusting what is on the parquet, so this runs whether or not the dataset has
# been rebuilt since the fold config last changed
data = flag_train_test_oot(data, config)
data = flag_cv_folds(
    data,
    config["min_training_date"],
    config["test_start_date"],
    config["cv_folds"],
    config["cv_test_years"])

data = standard_data_filter(data)

X_train, X_test, y_train, y_test, y_test_bin, no_of_classes, oot = prep_data_for_model_training(data, split_or_other_flag=True)

del data
gc.collect()

# Cut down to the feature count the same way script 12 does
var_importance = pd.read_csv("./results/shap_feature_importance.csv").sort_values("Mean SHAP Value", ascending=False)
columns_in_order = [col for col in var_importance["Feature"].tolist() if col in X_train.columns]

column_names = columns_in_order[0:num_of_features]
column_names = column_names + pd.Series(column_names).replace("fighter2", "fighterX").replace("fighter1", "fighter2").replace("fighterX", "fighter1").tolist()
column_names = column_names + [col for col in X_train.columns if "notformodel" in col]
column_names = column_names + ["fighter1_backtesting_odds", "fighter2_backtesting_odds"]

X_train = X_train[list(dict.fromkeys([col for col in column_names if col in X_train.columns]))].copy()
X_train = standard_feature_removal(
    X_train,
    open_odds_only=model_hyper_params["open_odds_only"],
    differentials_only=model_hyper_params["differential_features_only"],
    true_odds_only=model_hyper_params["true_odds_only"])

X_train["fighter1_odds_for_loss"] = X_train["fighter1_backtesting_odds"]
X_train["fighter2_odds_for_loss"] = X_train["fighter2_backtesting_odds"]

X_train.reset_index(drop=True, inplace=True)
y_train = y_train.reset_index(drop=True)

# Build the fold matrices once, so the timings below are the fit and nothing else
fold_matrices = []
for fold in range(1, config["cv_folds"] + 1):
    fold_col = f"notformodel_fold_{fold}_flag"
    train_dmatrix, test_dmatrix = create_dmatrix(
        X_train,
        y_train,
        X_train[X_train[fold_col] == "train"].index,
        X_train[X_train[fold_col] == "test"].index,
        model_hyper_params["base_margin_cols"],
        True,
        True)[:2]
    fold_matrices.append((train_dmatrix, test_dmatrix))

print(f"Timing {config['cv_folds']} folds on {X_train.shape[0]} rows and {X_train.shape[1]} columns, max_bin {max_bin}, nthread {nthread}")

del X_train
gc.collect()

def fit_one_fold(params, matrices):
    train_dmatrix, test_dmatrix = matrices
    model = xgb.train(
        params,
        train_dmatrix,
        num_boost_round=5000,
        evals=[(test_dmatrix, "eval")],
        early_stopping_rounds=10,
        verbose_eval=False)
    return model.best_iteration + 1

def time_all_folds(label, params, parallel=False):
    start = time.perf_counter()
    if parallel:
        with ThreadPoolExecutor(max_workers=config["cv_folds"]) as executor:
            rounds = list(executor.map(lambda matrices: fit_one_fold(params, matrices), fold_matrices))
    else:
        rounds = [fit_one_fold(params, matrices) for matrices in fold_matrices]
    elapsed = time.perf_counter() - start
    print(f"  {label:<34} {elapsed:7.2f} s   rounds {rounds}")
    return elapsed

for learning_rate in learning_rates:

    params = {
        "nthread": nthread,
        "learning_rate": learning_rate,
        "min_child_weight": 15,
        "subsample": 0.85,
        "colsample_bytree": 0.2,
        "max_depth": 4,
        "max_bin": max_bin,
        "gamma": 0,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "verbosity": 0,
        "num_class": no_of_classes,
        "random_state": config["seed_all"]
    }

    print(f"\nlearning_rate {learning_rate}")

    cpu_serial = time_all_folds("CPU, folds one after another", params)
    cpu_parallel = time_all_folds("CPU, folds in parallel", params, parallel=True)
    print(f"  {'':34} {cpu_serial / cpu_parallel:7.2f}x from running the folds in parallel")

    gpu_params = params.copy()
    gpu_params.update({"device": "cuda", "predictor": "gpu_predictor"})

    gpu_serial = time_all_folds("GPU, folds one after another", gpu_params)
    print(f"  {'':34} {cpu_serial / gpu_serial:7.2f}x GPU against CPU, both serial")

    # This last one is here to find out whether it works at all, not as a recommendation. Several
    # xgb.train calls against one CUDA device from one process is not a supported pattern, so treat
    # a crash or a daft number here as the answer rather than a bug to chase
    gpu_parallel = time_all_folds("GPU, folds in parallel", gpu_params, parallel=True)
    print(f"  {'':34} {gpu_serial / gpu_parallel:7.2f}x from running the folds in parallel")
