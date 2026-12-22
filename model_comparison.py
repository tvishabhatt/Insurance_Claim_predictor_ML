"""Compare regression models for claim prediction with 5-fold cross-validation.

Run from the project folder:  python model_comparison.py
The web app itself uses plain Linear Regression; this script shows how other models do on the same data.
"""
import glob
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

COLUMNS = ["age", "gender", "bmi", "bloodpressure", "diabetic", "children", "smoker", "region", "claim"]
CATEGORICAL = ["gender", "diabetic", "smoker", "region"]


def make(model):
    prep = ColumnTransformer(
        [("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    return Pipeline([("prep", prep), ("model", model)])


models = {
    "Linear Regression": make(LinearRegression()),
    "Random Forest": make(RandomForestRegressor(random_state=42)),
    "Gradient Boosting": make(GradientBoostingRegressor(random_state=42)),
}
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for path in sorted(glob.glob("sample_data/*.csv")):
    data = pd.read_csv(path)[COLUMNS].drop_duplicates().dropna()
    X, y = data.drop(columns="claim"), data["claim"]
    print(f"\n{path}  ({len(data)} rows after cleaning)")
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv, scoring=("r2", "neg_mean_absolute_error"))
        print(f"  {name:18s} R2 {s['test_r2'].mean():.3f} (+/- {s['test_r2'].std():.3f})   "
              f"MAE {-s['test_neg_mean_absolute_error'].mean():.0f}")
