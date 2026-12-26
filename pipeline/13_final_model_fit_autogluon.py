# This script fits XGBoost models to the final data

# import os
# os.environ["PYTHON_EXECUTABLE"] = r"E:\Programs\Miniconda_envs\mma_model\python.exe"
import os

# Use a simple ASCII path for temp files
os.environ["LIGHTGBM_CACHE_DIR"] = r"E:\Temp\lightgbm_cache"
os.environ["TMP"] = r"E:\Temp"
os.environ["TEMP"] = r"E:\Temp"

# Make sure the folder exists
os.makedirs(r"E:\Temp\lightgbm_cache", exist_ok=True)

import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.device_count())  # Should be > 0

# Read in global objects and packages
import fastparquet as fp
import joblib
import mlflow
import pandas as pd

from mma_functions.cleaning import standard_data_filter
from mma_functions.dataset import prep_data_for_model_training, trim_column_list
from mma_functions.modelling import log_metrics_xgboost_ensemble_mlflow
from mma_functions.pipelines import btest_model_and_log_mlflow
from mma_functions.tracking import log_metrics_odds_mlflow
from mma_functions.config import feature_control, model_hyper_params

from autogluon.tabular import TabularPredictor

# Set the new model version number
new_version_number = "4.0.1"

# Read in the data for training
data = fp.ParquetFile("./data/final_dataset/final_dataset.parquet").to_pandas() # pq.ParquetDataset('./data/final_dataset/').read().to_pandas()

# Apply standard filters
data = standard_data_filter(data, min_train_fights=model_hyper_params["min_train_fights"])

##########################################################################################
### Feature selection using config ###
##########################################################################################

# Read in the variable importance
var_importance = pd.read_csv("./results/shap_feature_importance.csv").sort_values("Mean SHAP Value", ascending=False)

# Ensure that the data columns are ordered in descending feature importance
# First list any columns not in the importance
[col for col in data.columns if col not in var_importance["Feature"].tolist()]

# Now select the columns
columns_in_order = var_importance["Feature"].tolist()
# Get rid of the last X results
columns_in_order = [col for col in columns_in_order if not ("_last_" in col and "_results" in col)]

    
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
columns_in_order = [col for col in feature_control["include_features"] if col in data.columns] + columns_in_order

# Remove any duplicates
columns_in_order = pd.Series(columns_in_order).drop_duplicates().tolist()

columns_in_order = trim_column_list(columns_in_order)

##########################################################################################
### Data prep for model ###
##########################################################################################

data["id"] = data.index.copy()

# Prep the data ready for model training
X_train, X_test, y_train, y_test, y_test_bin, no_of_classes, oot = prep_data_for_model_training(data, split_or_other_flag=True)

# # Remove other columns from training data as not required
# X_train = X_train[final_model_features]

train_df = pd.concat([
    pd.DataFrame(y_train),
    X_train[columns_in_order[0:1000]]],
    axis=1)

# Set up experiment training
mlflow.set_tracking_uri(uri="http://mlflow-mma-model.192.168.68.51.nip.io:8081")
mlflow.set_experiment("gt2_fights_xgboost_forest_v" + new_version_number)




##########################################################################################
### Model training
##########################################################################################

hyperparameters = {
    "RF": {},       # Random Forest
    "XT": {},       # Extra Trees
    "NN_TORCH": {},       # Neural Network
    "FASTAI": {},
    "KNN": {},
    "LR": {},
    "XGB": {},      # XGBoost
    "CAT": {}       # CatBoost (make sure catboost is installed)
}

# Train the models
predictor = TabularPredictor(label="outcome",  eval_metric="log_loss").fit(
    train_data=train_df,
    num_gpus=1,
    ag_args_fit={"num_cpus": 2},  # limit parallelism
    presets="best_quality",
    hyperparameters=hyperparameters,
    time_limit=3600  # 5 minutes
)

# Set this model's description for MLflow
model_description = "Autogluon"

probs = predictor.predict_proba(X_test[columns_in_order[0:1000]])

with mlflow.start_run():
    
    btest_model_and_log_mlflow(
        X_test[["id"]].merge(data, on="id", how="left"), # merge the data on the train to ensure the same order of rows, 
        probs.to_numpy(), 
        breakdown_cols=breakdown_cols, 
        breakdown_metrics=breakdown_metrics, 
        mlflow_description=model_description + "  - Test data", 
        target_column=target,
        backtesting_params=backtesting_params)

# Try different numbers of trees
# for num_trees in [1]:
for num_trees_i in list(range(1, 21, 2)) + list(range(25, 51, 5)) + list(range(60, len(xgboost_rf) + 1, 10)):
        
    if len(xgboost_rf) >= num_trees_i:
        
        # Start a new model run in MLflow
        with mlflow.start_run():
            
            # Log the initial metrics
            mlflow.log_params(params)
            mlflow.log_param("num_trees", num_trees_i)
            mlflow.log_param("Forest col proportion", colsample_bynode)
            mlflow.log_param("Forest subsample", subsample)
            mlflow.set_tag("Sample", "Train")
                        
            # Log the metrics of the forest with that many trees in MLflow
            log_metrics_xgboost_ensemble_mlflow(xgboost_rf[0:(num_trees_i)], X_train, y_train, model_hyper_params)
            
            # Log the predictions just from the odds for info
            log_metrics_odds_mlflow(X_train, y_train)
            
        # Start a new model run in MLflow
        with mlflow.start_run():
            
            # Log the initial metrics
            mlflow.log_params(params)
            mlflow.log_param("num_trees", num_trees_i)
            mlflow.log_param("Forest col proportion", colsample_bynode)
            mlflow.log_param("Forest subsample", subsample)
            mlflow.set_tag("Sample", "Test")
                        
            # Log the metrics of the forest with that many trees in MLflow
            log_metrics_xgboost_ensemble_mlflow(xgboost_rf[0:(num_trees_i)], X_test, y_test, model_hyper_params)
            
            # Log the predictions just from the odds for info
            log_metrics_odds_mlflow(X_test, y_test)


# Set the final number of models
final_forest_size = 1


# Save the model
joblib.dump(xgboost_rf[0:final_forest_size], "./results/final_xgboost_forest.joblib", compress=9)
