# Load all the packages and functions needed
import pandas as pd

from mma_functions.dataset import flag_cv_folds

# Three folds on a two year test period, which works out as:
#   fold 1: train 2012-01-01 to 2018-01-01, test 2018-01-01 to 2020-01-01
#   fold 2: train 2014-01-01 to 2020-01-01, test 2020-01-01 to 2022-01-01
#   fold 3: train 2016-01-01 to 2022-01-01, test 2022-01-01 to 2024-01-01
MIN_TRAINING_DATE = "2012-01-01"
TEST_START_DATE = "2024-01-01"
N_FOLDS = 3
TEST_YEARS = 2

# A fight on each side of every boundary, with the answer written out next to it. The columns are
# the date, the period it lands in, then the flag each of the three folds should give it
EXAMPLE_FIGHTS = [
    ("2011-06-01", "before the min training date", "excluded", "excluded", "excluded"),
    ("2011-12-31", "before the min training date", "excluded", "excluded", "excluded"),
    ("2012-01-01", "fold 1 training window",      "train",    "excluded", "excluded"),
    ("2013-06-01", "fold 1 training window",      "train",    "excluded", "excluded"),
    ("2014-01-01", "folds 1 and 2 training",      "train",    "train",    "excluded"),
    ("2015-06-01", "folds 1 and 2 training",      "train",    "train",    "excluded"),
    ("2016-01-01", "all three folds training",    "train",    "train",    "train"),
    ("2017-12-31", "all three folds training",    "train",    "train",    "train"),
    ("2018-01-01", "fold 1 test period",          "test",     "train",    "train"),
    ("2019-12-31", "fold 1 test period",          "test",     "train",    "train"),
    ("2020-01-01", "fold 2 test period",          "excluded", "test",     "train"),
    ("2021-12-31", "fold 2 test period",          "excluded", "test",     "train"),
    ("2022-01-01", "fold 3 test period",          "excluded", "excluded", "test"),
    ("2023-12-31", "fold 3 test period",          "excluded", "excluded", "test"),
    ("2024-01-01", "the test sample",             "excluded", "excluded", "excluded"),
    ("2025-06-01", "the oot sample",              "excluded", "excluded", "excluded"),
]

def test_flag_cv_folds():
    # Build the example fights
    example = pd.DataFrame(
        EXAMPLE_FIGHTS,
        columns=["date", "period", "expected_fold_1", "expected_fold_2", "expected_fold_3"])
    example["date"] = pd.to_datetime(example["date"])
    
    flagged = flag_cv_folds(example, MIN_TRAINING_DATE, TEST_START_DATE, N_FOLDS, TEST_YEARS)
    
    # Compare each fold against the answer on the row
    for fold in range(1, N_FOLDS + 1):
        wrong = flagged[flagged[f"notformodel_fold_{fold}_flag"] != flagged[f"expected_fold_{fold}"]]
        assert len(wrong) == 0, f"Fold {fold} got these rows wrong:\n{wrong.to_string()}"
    
    # Nothing beyond the folds asked for
    assert f"notformodel_fold_{N_FOLDS + 1}_flag" not in flagged.columns, "Only the folds asked for are flagged"
    
