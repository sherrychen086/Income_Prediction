# Income Prediction with Census Data

This project predicts whether a person's annual income is above 50K using the UCI Adult / Census Income dataset. It was refactored from an exploratory notebook into a lightweight machine learning project with reusable Python modules, a one-command pipeline, saved models, and reproducible evaluation reports.

## Project Highlights

- Binary classification target: `<=50K` vs `>50K`
- Dataset: Adult / Census Income dataset
- Preprocessing: missing value imputation, feature dropping, one-hot encoding, numerical standardization
- Models: Decision Tree, GaussianNB, BernoulliNB, MultinomialNB, ComplementNB
- Evaluation: accuracy, precision, recall, F1, ROC AUC, PR AUC, prediction time
- Outputs: processed data, trained models, metrics, ROC curve, PR curve

## Project Structure

```text
Income_Prediction/
├─ data/
│  ├─ raw/                 # Original Adult dataset files
│  └─ processed/           # Generated train/test feature files
├─ models/                 # Generated model and preprocessing artifacts
├─ notebooks/              # Original exploratory notebook
├─ legacy/                 # Original unrefactored project files
├─ reports/
│  └─ figures/             # Generated evaluation plots
├─ docs/                   # GitHub Pages static report
├─ src/
│  └─ income_prediction/
│     ├─ data.py           # Data loading
│     ├─ preprocessing.py  # Data cleaning and feature engineering
│     ├─ train.py          # Model training
│     ├─ evaluate.py       # Metrics and plots
│     └─ pipeline.py       # End-to-end workflow
├─ run_pipeline.py
├─ requirements.txt
└─ README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run the Full Pipeline

```bash
python run_pipeline.py
```

The pipeline will:

1. Load raw train and test data from `data/raw/`
2. Preprocess features and labels
3. Save processed datasets to `data/processed/`
4. Train and tune a decision tree
5. Train multiple Naive Bayes baselines
6. Evaluate all models on the test set
7. Save metrics to `reports/`
8. Save ROC and PR curves to `reports/figures/`
9. Save model artifacts to `models/`

## Current Modeling Approach

The preprocessing follows the original notebook logic:

- Drops `fnlwgt`, `capital-gain`, and `capital-loss`
- Fills missing `workclass`, `occupation`, and `native-country` values with training-set modes
- Converts income labels to `0` and `1`
- Standardizes numerical features:
  - `age`
  - `education-num`
  - `hours-per-week`
- One-hot encodes categorical features and aligns test columns to training columns

## Outputs

Generated files include:

```text
data/processed/train_features.csv
data/processed/train_labels.csv
data/processed/test_features.csv
data/processed/test_labels.csv
models/decision_tree.joblib
models/naive_bayes_bundle.joblib
models/preprocessing_artifacts.joblib
reports/metrics.csv
reports/metrics.json
reports/figures/roc_curve.png
reports/figures/pr_curve.png
```

## GitHub Pages Report

The static portfolio page is available in `docs/index.html`. To publish it on GitHub Pages:

1. Push this repository to GitHub
2. Open repository Settings
3. Go to Pages
4. Set the source to `Deploy from a branch`
5. Select the main branch and `/docs` folder

The page uses the generated model metrics and figures from the pipeline output.

## Notes

The original notebook is preserved in `notebooks/process.ipynb` for exploratory analysis and visualization history. The recommended reproducible entry point is now `python run_pipeline.py`.
