from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from werkzeug.utils import secure_filename
import os

import joblib


app = Flask(__name__)
os.makedirs("uploads", exist_ok=True)

# These remember the current state while the app is running
df = None            # uploaded dataset
trained = False      # becomes True after the model is trained
dataset_name = ""

REQUIRED = ["age", "gender", "bmi", "bloodpressure", "diabetic",
            "children", "smoker", "region", "claim"]

# Text columns must only contain these values (same as the Predict form)
ALLOWED = {
    "gender": ["female", "male"],
    "diabetic": ["No", "Yes"],
    "smoker": ["No", "Yes"],
    "region": ["northeast", "northwest", "southeast", "southwest"],
}
NUMERIC = ["age", "bmi", "bloodpressure", "children", "claim"]


@app.route("/")
def home():
    return render_template("index.html", uploaded=df is not None, trained=trained)


# --------------------------------
# 1. UPLOAD
# --------------------------------
@app.route("/upload", methods=["GET", "POST"])
def upload():
    global df, trained, dataset_name

    if request.method == "POST":
        file = request.files["dataset"]
        if not file or file.filename == "":
            return render_template("upload.html", error="Please choose a CSV file.")
        safe_name = secure_filename(file.filename)

        # Read the CSV
        try:
            data = pd.read_csv(file)
        except Exception:
            return render_template("upload.html", error="This file could not be read. Please upload a CSV file.")

        # Check that the required columns are present
        missing = [c for c in REQUIRED if c not in data.columns]
        if missing:
            return render_template("upload.html", error="Missing columns: " + ", ".join(missing))

        # Numeric columns must contain numbers
        for column in NUMERIC:
            if pd.to_numeric(data[column], errors="coerce").isna().sum() > data[column].isna().sum():
                return render_template("upload.html", error="Column '" + column + "' must contain only numbers.")

        # Text columns must contain the expected values
        for column, values in ALLOWED.items():
            wrong = set(data[column].dropna().astype(str)) - set(values)
            if wrong:
                return render_template(
                    "upload.html",
                    error="Column '" + column + "' has unexpected values: " + ", ".join(sorted(wrong))
                          + ". Allowed: " + ", ".join(values))

        # Save dataset
        data.to_csv("uploads/" + safe_name, index=False)
        df = data
        dataset_name = safe_name
        trained = False          # new data means the model must be trained again

        return render_template(
            "upload.html",
            success=True,
            name=safe_name,
            rows=data.shape[0],
            columns=data.shape[1],
            table=data.head(5).to_html(index=False, border=0, classes="preview")
        )

    return render_template("upload.html")


# --------------------------------
# 2. TRAIN
# --------------------------------
@app.route("/train", methods=["GET", "POST"])
def train():
    global trained

    # Dataset must be uploaded first
    if df is None:
        return render_template("upload.html", warning="Please upload a dataset first.")

    if request.method == "POST":
        data = df.copy()

        # Data Cleaning
        data = data[REQUIRED]          # keep only the 8 features + claim, ignore other columns
        data = data.drop_duplicates()
        data = data.dropna()

        # Label Encoding
        encoders = {}
        for column in ["gender", "diabetic", "smoker", "region"]:
            encoder = LabelEncoder()
            data[column] = encoder.fit_transform(data[column].astype(str))
            encoders[column] = encoder

        # Separate Input and Output
        y = data["claim"]
        X = data.drop("claim", axis=1)

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

        # Train Linear Regression Model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Accuracy
        prediction = model.predict(X_test)
        accuracy = round(r2_score(y_test, prediction) * 100, 2)
        mae = round(mean_absolute_error(y_test, prediction), 2)

        # Save Model
        joblib.dump(model, "model.pkl")
        joblib.dump(encoders, "encoders.pkl")
        joblib.dump(X.columns.tolist(), "feature_columns.pkl")
        trained = True

        return render_template(
            "train.html",
            done=True,
            name=dataset_name,
            rows=data.shape[0],
            columns=data.shape[1],
            accuracy=accuracy,
            mae=mae
        )

    # GET: show dataset info and the Train button
    return render_template("train.html", name=dataset_name,
                           rows=df.shape[0], columns=df.shape[1])


# --------------------------------
# 3. PREDICT
# --------------------------------
@app.route("/predict", methods=["GET", "POST"])
def predict():

    # Upload first, then train
    if df is None:
        return render_template("upload.html", warning="Please upload a dataset first.")
    if not trained:
        return render_template("train.html", name=dataset_name,
                               rows=df.shape[0], columns=df.shape[1],
                               warning="Please train the model first.")

    if request.method == "POST":
        model = joblib.load("model.pkl")
        encoders = joblib.load("encoders.pkl")
        feature_columns = joblib.load("feature_columns.pkl")

        # Get values from form
        input_data = pd.DataFrame({
            "age": [float(request.form["age"])],
            "gender": [request.form["gender"]],
            "bmi": [float(request.form["bmi"])],
            "bloodpressure": [float(request.form["bloodpressure"])],
            "diabetic": [request.form["diabetic"]],
            "children": [int(request.form["children"])],
            "smoker": [request.form["smoker"]],
            "region": [request.form["region"]]
        })

        # Encode categorical values
        for column in ["gender", "diabetic", "smoker", "region"]:
            input_data[column] = encoders[column].transform(input_data[column])

        input_data = input_data[feature_columns]

        # Predict (claim cannot be negative)
        result = round(max(model.predict(input_data)[0], 0), 2)
        return render_template("predict.html", result=result)

    return render_template("predict.html")


if __name__ == "__main__":
    app.run(debug=True)