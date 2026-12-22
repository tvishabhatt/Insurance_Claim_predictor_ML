# Insurance Claim Predictor

A small Flask web app that lets you upload an insurance claims CSV, train a regression model on it, and predict the claim amount for a new customer. A separate script compares several regression models with cross-validation.

## What it does

1. **Upload:** reads a CSV and validates it. Required columns must be present, numeric columns must contain numbers, and text columns may only hold the expected values (for example, region must be northeast, northwest, southeast or southwest).
2. **Train:** removes duplicates and missing rows, label-encodes the text columns, makes an 80/20 train/test split (`random_state=42`), trains a **Linear Regression** model and shows the **R² score** and **MAE** on the test set.
3. **Predict:** enter age, gender, BMI, blood pressure, diabetic status, children, smoker status and region to get a predicted claim amount (never below 0).

## Data

Two sample files are in `sample_data/`:

| File | Rows after cleaning | Notes |
|---|---|---|
| `insurance_claim_data.csv` | 1,332 (1,340 raw) | 8 rows removed for missing age or region |
| `insurance_claim_data_2.csv` | 1,000 | no missing values; also has extra columns the app ignores |

- **Dataset 1 source:** the public "Insurance Claim" dataset (Kaggle). The data is synthetic.
- **Dataset 2 source:** origin unknown. It is a second sample file used only for testing, and it may be generated data.
- **Target:** `claim` (claim amount).
- **Inputs (8):** age, gender, bmi, bloodpressure, diabetic, children, smoker, region.

## Results

**In the app** (first dataset, single 80/20 split): R² = 72.25%, MAE = 4,969.

**5-fold cross-validation** (`python model_comparison.py`), which is more reliable than one split:

| Model | Dataset 1 (R², MAE) | Dataset 2 (R², MAE) |
|---|---|---|
| Linear Regression | 0.70, 4,965 | 0.81, 3,612 |
| Random Forest | 0.80, 4,023 | 0.77, 3,951 |
| Gradient Boosting | **0.81**, **3,866** | 0.78, 3,881 |

- On dataset 1, tree-based models beat Linear Regression by about 0.10 to 0.11 R², so a non-linear model suits it better.
- On dataset 2, Linear Regression is the best of the three.
- One-hot encoding the text columns instead of label encoding made no practical difference for Linear Regression (R² 0.699 against 0.697 on dataset 1), so the app keeps the simpler label encoding.
- The app uses Linear Regression because it is simple and easy to explain. It does not use the better models.

![Analysis result page](images/)

## Project structure

```
Insurance_Claim_Predictor/
├── app.py                 Flask app: upload, train, predict
├── model_comparison.py    5-fold cross-validation of three models
├── templates/             upload, train and predict pages
├── static/style.css
├── sample_data/           two sample CSVs
├── uploads/               uploaded files are saved here
└── requirements.txt
```

The trained model files (`model.pkl`, `encoders.pkl`, `feature_columns.pkl`) are created when you click Train and are not stored in the repository.

## How to run

```
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, upload a sample CSV, click Train, then Predict. To repeat the model comparison: `python model_comparison.py`.

## Limitations

- **Simple model:** Linear Regression, no hyperparameter tuning, and the in-app score comes from a single random split.
- **Single user:** the uploaded data and the trained state are held in memory, so the app suits one person at a time (a demo, not a production service).
- Small datasets (about 1,000 to 1,300 rows). Results will vary with the data, and this is not suitable for real insurance pricing.
#
