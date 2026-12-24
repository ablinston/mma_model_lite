# This script fits XGBoost models to the final data

import gc
# import h2o
# from h2o.automl import H2OAutoML
from hyperopt import hp, STATUS_OK, tpe, fmin, rand, Trials # hyperparameter optimisation functions
from hyperopt.atpe import suggest as atpe_suggest
from hyperopt.early_stop import no_progress_loss
from hyperopt.pyll import scope
import hyperopt
import itertools
# import lightgbm as lgb
import mlflow
import pickle
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import LabelEncoder, label_binarize
import xgboost as xgb
import warnings

# Read in global objects and packages
import fastparquet as fp
import numpy as np
import pandas as pd
from yaml import dump

from mma_functions.cleaning import standard_data_filter
from mma_functions.dataset import list_swap_fighter1_fighter2, prep_data_for_model_training, standard_feature_removal, trim_column_list
from mma_functions.features import switch_fighter1_fighter2
from mma_functions import modelling
from mma_functions.modelling import objective_xgboost_features_mlflow
from mma_functions.tracking import get_params_by_run_name
from mma_functions.config import config, feature_control, model_hyper_params

np.warnings = warnings # to avoid ATPE error with hyperopt

# Read in the data for training
data = fp.ParquetFile("./data/final_dataset/final_dataset.parquet").to_pandas() # pq.ParquetDataset('./data/final_dataset/').read().to_pandas()


##########################################################################################
### Filtering ###
##########################################################################################

# Apply standard filters
data = standard_data_filter(data, min_train_fights=model_hyper_params["min_train_fights"])

if model_hyper_params["switch_all_fighters_and_stack"] == True:
    data = pd.concat([
        data,
        switch_fighter1_fighter2(data, [True] * len(data))
    ])
else:
    # Switch fighers if necessary
    if model_hyper_params["switch_fighters_with_odds"] == True:
        data = switch_fighter1_fighter2(data, data["fighter1_backtesting_odds"] > data["fighter2_backtesting_odds"])
    if model_hyper_params["switch_fighters_randomly"] == True: # Commented this out because I don't think we want random for the RF
        np.random.seed(seed=config["seed_all"] + 8451)
        data = switch_fighter1_fighter2(data, np.random.choice([True, False], size=len(data)))


##########################################################################################
### Data prep for model ###
##########################################################################################

# Prep the data ready for model training. Create a master for the train because we will vary the number of features
X_train_master, X_test, y_train, y_test, y_test_bin, no_of_classes, oot = prep_data_for_model_training(data, split_or_other_flag=True)


##########################################################################################
### Feature selection - Varies ###
##########################################################################################


# Read in the variable importance
var_importance = pd.read_csv("./results/shap_feature_importance.csv").sort_values("Mean SHAP Value", ascending=False)

# Ensure that the data columns are ordered in descending feature importance
# First list any columns not in the importance
[col for col in X_train_master.columns if col not in var_importance["Feature"].tolist()]

# Now select the columns
columns_in_order = var_importance["Feature"].tolist()
# Get rid of the last X results
columns_in_order = [col for col in columns_in_order if not ("_last_" in col and "_results" in col)]

# Remove adjsum columns that don't make as much sense
columns_in_order = [col for col in columns_in_order if not (("_adjsum" in col))] # or ('_adj' in col and '_minus' in col))]

# Add on other columns needed
columns_in_order = columns_in_order + [col for col in X_train_master.columns if "notformodel" in col and col not in columns_in_order]
    
if model_hyper_params["odds_to_use"] == "best_closing_odds":
    columns_in_order = [col for col in columns_in_order if "mean_closing_odds" not in col]
else:
    columns_in_order = [col for col in columns_in_order if "best_closing_odds" not in col]
    
# Remove true odds if not only using them to avoid too much emphasis on odds
if model_hyper_params["true_odds_only"] == True:
    columns_in_order = [col for col in columns_in_order if not ("true" not in col and "odds" in col)]
else:
    columns_in_order = [col for col in columns_in_order if not ("true" in col and "odds" in col)]
    
# Remove columns we wish to exclude
columns_in_order = [col for col in columns_in_order if not any(substr in col for substr in feature_control["exclude_strings"])]

# Ensure we always keep the requested columns by putting them at the top
columns_in_order = [col for col in feature_control["include_features"] if col in X_train_master.columns] + columns_in_order

# Add on the odds needed for custom loss and backtesting
columns_in_order += ["fighter1_backtesting_odds", "fighter2_backtesting_odds"]

# The shap ranking doesn't always have both the fighter1 and the fighter2 version of a feature in
# it, so put any missing twin on the end. They go after the ranked columns so the importance order
# the search takes its top N from is untouched, but they are there for the objective to mirror to
columns_in_order += [col for col in list_swap_fighter1_fighter2(columns_in_order) if col not in columns_in_order]

# Remove any duplicates
columns_in_order = pd.Series(columns_in_order).drop_duplicates().tolist()

# Remove any columns not in the data
columns_in_order = [col for col in columns_in_order if col in X_train_master.columns]

# Select only the needed columns without duplicates
X_train_master = X_train_master.loc[:, ~X_train_master.columns.duplicated()].copy()[columns_in_order]

# Now remove any columns that aren't wanted in a training dataset
X_train_master = standard_feature_removal(X_train_master, open_odds_only=model_hyper_params["open_odds_only"], differentials_only=model_hyper_params["differential_features_only"], true_odds_only=model_hyper_params["true_odds_only"])

# Create the empty training data for the inner optimisations
X_train = None


# Set up experiment training
mlflow.set_tracking_uri(uri="http://mlflow-mma-model.192.168.68.51.nip.io:8081")
experiment_name = "fights_gt2_v4"
mlflow.set_experiment(experiment_name)


##########################################################################################
### XGBoost
##########################################################################################

trials = Trials()

space = {
    # Set the feature objective params
    "max_evals": 150,
    "random_evals": 30, # how many random trials to run before handing over to ATPE
    "num_of_features": scope.int(hp.quniform("num_of_features", 30, 350, 5)),
    "split_dec_or_other": False, # model_hyper_params['split_or_other_exclude'], # Want it to be in the test data for cross validation regardless
    "hyperopt_early_stopping": 25
}

# Whether to drop near duplicate features, e.g. the bayes and ratio versions of the same stat.
# Read in the inner optimisation and again when the final feature set is saved, so both have to
# agree. If this ever goes back to being an hp.choice, the save at the end needs the value off the
# best trial instead
trim_model_features = True

# Set the hyperopt parameters for the inner optimisation
params_inner = {
     "nthread": 3, # Only applies to CPU cores
     "learning_rate": hp.uniform("learning_rate", 0.005, 0.1), # Learning rate #  0.01-0.2 is considered low-moderate learning rates
     "min_child_weight": hp.quniform("min_child_weight", 8, 30, 1), # The min observations that should be left in a leaf node    
     "subsample": hp.quniform("subsample", 0.2, 1, 0.01), #0.85,
     "colsample_bytree": hp.quniform("colsample_bytree", 0.01, 0.8, 0.01),
     "max_depth": hp.quniform("max_depth", 1, 10, 1),
     "max_bin": 100, # used in the hist method to speed up, this says how many bins the vars should be split into
     "objective": "multi:softprob", # Multi classification objective
     "eval_metric": "mlogloss",       # Evaluation metric
     "tree_method": "hist",      # Use GPU accelerated algorithm
    #  "device": "cuda",           # Use CUDA / GPU
    #  "predictor": "gpu_predictor",   # Use GPU for prediction
     "verbosity": 1,
     "num_class": no_of_classes,
     "n_folds": config["cv_folds"],
     "random_state": config["seed_all"] + 39,
     "num_iterations": 5000,
     "early_stopping_rounds": 20,
     'reg_alpha': hp.uniform('reg_alpha', 0, 5), # L1 regularisation
     'reg_lambda': hp.uniform('reg_lambda', 0, 10), # L2 regularisation
     "gamma": hp.uniform("gamma", 0, 10), # controls when the nodes have a sufficient enough split
     "exclude_split_other_from_train": True, # hp.choice('exclude_split_other_from_train', [True, False]),  # Almost all best trials end up with this as True
     "switch_all_fighters_and_stack": model_hyper_params["switch_all_fighters_and_stack"],
     "win_loss_only": True, # hp.choice('win_loss_only', [True, False]), # Almost all best trials end up with this as True
     "loss_function" : model_hyper_params["loss_function"],
     "trim_model_features": trim_model_features, #hp.choice('trim_model_features', [True, False]),
     "base_margin_cols": model_hyper_params["base_margin_cols"] 
}

# hyperopt only hands the objective its params, so everything else it needs has to be put on the
# modelling module first. It looks these up in its own globals, not in this script's
modelling.X_train_master = X_train_master
modelling.y_train = y_train
modelling.params_inner = params_inner


best = fmin(fn=objective_xgboost_features_mlflow,
            space=space,
            algo=atpe_suggest,
            max_evals=100,
            trials=trials)

#########################################
### MANUALLY SET

chosen_number_of_features = 196

#########################################

# Find more accurate parameters
trials = Trials()

params_inner.update({
    "learning_rate": hp.uniform("learning_rate", 0.002, 0.1),
    "max_bin": 256
})
modelling.params_inner = params_inner

space = {
    # Set the feature objective params
    "max_evals": 1000,
    "random_evals": 30, # how many random trials to run before handing over to ATPE
    "num_of_features": hp.choice("num_of_features", [chosen_number_of_features]), # , 1000, 2000, len(X_train_master)]),
    "split_dec_or_other": False, # model_hyper_params['split_or_other_exclude'], # Want it to be in the test data for cross validation regardless
    "hyperopt_early_stopping": 50
}

best = fmin(fn=objective_xgboost_features_mlflow,
            space=space,
            algo=atpe_suggest,
            max_evals=1,
            trials=trials)

# # Output the feature set if we want to use it for the model
# X_train.columns.to_series().to_csv('./results/2014+_feature_set_6.csv', index = False)
# Convert column names to a list
column_names = X_train_master.columns.tolist()[0:chosen_number_of_features]

# Ensure that both fighter1 and fighter2 versions of columns are in there
column_names = column_names + list_swap_fighter1_fighter2(column_names)

if trim_model_features:
    column_names = trim_column_list(column_names)

# Save to a YAML file
with open("./configs/final_model_features.yaml", "w") as file:
    dump(pd.Series(column_names).unique().tolist(), file, default_flow_style=False)

# Save the parameters from the run picked out in MLflow so script 13 can read them in. Left as None it saves nothing

#########################################
### MANUALLY SET

run_name = "adorable-cow-177"

#########################################


if run_name:
    run_params = get_params_by_run_name(experiment_name, run_name)

    # MLflow gives everything back as strings. Whole numbers go back to ints as xgboost won't take a max_depth of 6.0
    for key, value in run_params.items():
        try:
            value = float(value)
            run_params[key] = int(value) if value.is_integer() else value
        except ValueError:
            pass

    with open("./configs/xgboost_params.yaml", "w") as file:
        dump(run_params, file, default_flow_style=False)
