# Dubai Property Price Predictor

A machine learning notebook for predicting Dubai apartment transaction value from property, location, amenity, and time based features.

This project trains several regression models on Dubai property transaction data, compares their validation performance, and builds a weighted ensemble for final test predictions.

The goal is simple: take raw real estate transaction records, clean them into a modeling table, respect time order, and predict `actual_worth`.

## What it does

The notebook builds a full tabular machine learning pipeline:

* Loads transaction data from `Transactions.csv`
* Filters the dataset to apartments only
* Removes Arabic duplicate columns and high leakage metadata
* Creates date features from transaction date
* Handles missing nearest landmark, metro, and mall information
* Creates amenity indicator features
* Splits the data by time instead of random sampling
* Trains CatBoost, XGBoost, MLP, Ridge, and ElasticNet models
* Evaluates models with RMSE and MAE
* Combines model predictions using a Ridge based ensemble

## Project status

This is a notebook first machine learning project.

It does not include a web app, API, saved model artifact, or packaged training script yet. The main work is contained in `work.ipynb`.

## Repository structure

```text
.
├── work.ipynb
├── building_name_en_counts.csv
├── nearest_landmark_en_counts.csv
├── nearest_mall_en_counts.csv
├── nearest_metro_en_counts.csv
├── rooms_en_counts.csv
├── year_counts.csv
├── catboost_info
│   ├── catboost_training.json
│   ├── learn_error.tsv
│   └── time_left.tsv
├── ml_work.code-workspace
└── .gitignore
```

## Data

The notebook expects a raw file named:

```text
Transactions.csv
```

This file is not included in the repository.

The expected target column is:

```text
actual_worth
```

The original dataset used in the notebook contains more than 1.6 million transaction rows before filtering.

After filtering to flats, the notebook reports:

```text
1,031,039 flat transactions
```

After cleaning and preprocessing, the model uses a time based split:

| Split      | Years        |    Rows | Features |
| ---------- | ------------ | ------: | -------: |
| Train      | 2007 to 2022 | 560,592 |       16 |
| Validation | 2023         | 111,249 |       16 |
| Test       | 2024 to 2025 | 358,002 |       16 |

## Features

The final training table uses property, location, amenity, and time features.

Core features include:

| Feature               | Description                                  |
| --------------------- | -------------------------------------------- |
| `reg_type_id`         | Registration type id                         |
| `area_id`             | Dubai area id                                |
| `nearest_landmark_en` | Nearest landmark                             |
| `nearest_metro_en`    | Nearest metro station                        |
| `nearest_mall_en`     | Nearest mall                                 |
| `rooms_en`            | Room category                                |
| `has_parking`         | Parking availability flag                    |
| `procedure_area`      | Property area                                |
| `year`                | Transaction year                             |
| `month`               | Transaction month                            |
| `quarter`             | Transaction quarter                          |
| `time_index`          | Days since first transaction date            |
| `has_landmark`        | Whether a nearest landmark is available      |
| `has_metro`           | Whether a nearest metro station is available |
| `has_mall`            | Whether a nearest mall is available          |
| `amenities_count`     | Count of available amenity references        |

## Preprocessing

The notebook performs these steps:

1. Load raw transaction records.
2. Keep only rows where `property_sub_type_en` is `Flat`.
3. Drop Arabic language columns.
4. Drop transaction ids, procedure ids, rent fields, meter price fields, property names, project names, and other metadata.
5. Drop rows with missing `rooms_en`.
6. Convert `instance_date` to datetime.
7. Sort transactions chronologically.
8. Extract `year`, `month`, `quarter`, and `time_index`.
9. Fill missing amenity fields with `None`.
10. Create binary flags for landmark, metro, and mall availability.
11. Create `amenities_count`.
12. Keep years from 2007 to 2025.
13. Remove non apartment room labels such as `Office`, `Shop`, and `Single Room`.
14. Split the data by year.

The target is transformed with:

```python
np.log1p(actual_worth)
```

Predictions are converted back with:

```python
np.expm1(prediction)
```

## Models

The notebook trains five base models.

| Model             | Input encoding                       | Target           |
| ----------------- | ------------------------------------ | ---------------- |
| CatBoostRegressor | Native categorical handling          | log actual worth |
| XGBRegressor      | One hot encoded categorical features | log actual worth |
| MLPRegressor      | One hot encoded and scaled features  | log actual worth |
| Ridge             | One hot encoded and scaled features  | log actual worth |
| ElasticNet        | One hot encoded and scaled features  | log actual worth |

A final ensemble is trained using Ridge on validation predictions.

## Validation results

Saved notebook outputs report the following validation metrics for 2023.

| Model                   | Validation RMSE | Validation MAE |
| ----------------------- | --------------: | -------------: |
| Baseline mean predictor |       4,174,508 |   Not reported |
| CatBoost                |       3,025,959 |        603,842 |
| XGBoost                 |       2,494,161 |        475,316 |
| MLP                     |       3,296,119 |      1,033,942 |
| Ridge                   |       3,515,531 |      1,071,017 |
| ElasticNet              |       4,189,381 |      1,080,468 |

XGBoost has the strongest validation RMSE and MAE among the individual models in the saved notebook run.

## Ensemble

The final ensemble uses validation predictions from all five models.

Saved notebook output:

```text
Ensemble weights:
CatBoost    0.29439606
XGBoost     0.47934654
MLP         0.05398162
Ridge       0.17227579
ElasticNet  0.00000000
```

The final test result on 2024 to 2025 transactions is:

| Metric    |     Value |
| --------- | --------: |
| Test RMSE | 2,566,673 |
| Test MAE  |   745,642 |

## Generated analysis files

The notebook writes several count files for exploratory analysis.

| File                             | Purpose                        |
| -------------------------------- | ------------------------------ |
| `nearest_landmark_en_counts.csv` | Landmark frequency counts      |
| `nearest_metro_en_counts.csv`    | Metro station frequency counts |
| `nearest_mall_en_counts.csv`     | Mall frequency counts          |
| `rooms_en_counts.csv`            | Room category frequency counts |
| `year_counts.csv`                | Year frequency counts          |
| `catboost_info/`                 | CatBoost training logs         |

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn catboost xgboost notebook
```

## Running the notebook

Place the raw transaction file in the project root:

```text
Transactions.csv
```

Then start Jupyter:

```bash
jupyter notebook work.ipynb
```

Run the notebook from top to bottom.

You can also execute it from the command line:

```bash
jupyter nbconvert --to notebook --execute work.ipynb --output executed_work.ipynb
```

## Reproducibility notes

The repository currently does not include:

* `Transactions.csv`
* `requirements.txt`
* saved model files
* a training script
* an inference script

To reproduce the saved metrics, use the same raw transaction export and run `work.ipynb` sequentially.

## Current limitations

* The raw dataset is not included.
* The project is notebook based, not packaged as a reusable Python module.
* There is no saved trained model.
* There is no prediction API.
* There is no inference script for new property rows.
* The CatBoost model was trained without a validation set passed into `fit`, so `use_best_model=True` was disabled by CatBoost during training.
* The ensemble weights are fitted on the validation year, then evaluated on the test years.
* The model does not include macroeconomic variables, interest rates, nearby school data, walkability, building age, or market sentiment.
* The project does not currently include automated tests.

## Recommended next steps

To make the repository production ready:

* Add `requirements.txt`
* Add a clean `src/` training pipeline
* Add `train.py`
* Add `predict.py`
* Save fitted preprocessors and models with `joblib`
* Add a small sample dataset or data schema
* Add model cards for each trained model
* Add feature importance plots
* Add residual analysis
* Add time based cross validation
* Add a simple Streamlit or FastAPI inference app
* Remove `.DS_Store` from the repo
* Add `catboost_info/` to `.gitignore` if training logs should not be committed

## Suggested requirements file

```text
pandas
numpy
matplotlib
scikit-learn
catboost
xgboost
notebook
```

## Suggested gitignore additions

```text
.DS_Store
__pycache__/
.ipynb_checkpoints/
.venv/
catboost_info/
*.pkl
*.joblib
Transactions.csv
```
