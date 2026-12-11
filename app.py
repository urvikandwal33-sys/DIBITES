import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Diabetes Risk Prediction - Academic Demo", page_icon="🩺", layout="wide")
st.title("Diabetes Prediction and Early Detection System")
st.caption("BCA AI/ML Major Project | Urvi | Roll No. 59")
st.warning("Educational demonstration only. This model is not a medical device and cannot diagnose diabetes. Do not use its output to make health decisions.")

DATA_PATH = Path("data/diabetes.csv")

@st.cache_data
def load_data():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        # Public OpenML dataset; internet is required on first run if no local CSV is supplied.
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(name="diabetes", version=1, as_frame=True)
        df = bunch.frame.copy()
        # OpenML versions can use different target/column labels; normalize below.
    return df

def prepare(df):
    df = df.copy()
    # Standard Pima dataset column names
    aliases = {
        "Pregnancies":"Pregnancies", "Glucose":"Glucose", "BloodPressure":"BloodPressure",
        "SkinThickness":"SkinThickness", "Insulin":"Insulin", "BMI":"BMI",
        "DiabetesPedigreeFunction":"DiabetesPedigreeFunction", "Age":"Age", "Outcome":"Outcome"
    }
    df.columns = [str(c).strip() for c in df.columns]
    if "Outcome" not in df.columns:
        # OpenML fallback: use last column as target if no Outcome column is found.
        df = df.rename(columns={df.columns[-1]:"Outcome"})
    required = list(aliases.keys())
    if not all(c in df.columns for c in required):
        st.error("Dataset columns do not match the expected Pima diabetes format. Use the CSV template described in README.md.")
        st.stop()
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Outcome"])
    # In the Pima dataset, zero is a missing-value code for several measurements.
    for c in ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]:
        df.loc[df[c] == 0, c] = np.nan
    df["Outcome"] = df["Outcome"].astype(int)
    return df

@st.cache_resource
def train_model(data):
    features = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]
    X = data[features]
    y = data["Outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    imputer = SimpleImputer(strategy="median")
    X_train_i = imputer.fit_transform(X_train)
    X_test_i = imputer.transform(X_test)
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(X_train_i, y_train)
    pred = model.predict(X_test_i)
    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 score": f1_score(y_test, pred, zero_division=0),
        "Confusion matrix": confusion_matrix(y_test, pred)
    }
    return model, imputer, features, metrics

try:
    raw = load_data()
    df = prepare(raw)
    model, imputer, features, metrics = train_model(df)
except Exception as e:
    st.error(f"Could not load/train the model: {e}")
    st.info("See README.md for dataset setup. Place the Pima Indians Diabetes CSV at data/diabetes.csv.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Prediction demo", "Model evaluation", "Dataset overview"])
with tab1:
    st.subheader("Enter example values")
    st.write("Use fictional/sample values for this classroom demonstration; do not enter private medical information.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=110.0)
    with c2:
        bp = st.number_input("Blood pressure", min_value=0.0, max_value=200.0, value=70.0)
        skin = st.number_input("Skin thickness", min_value=0.0, max_value=100.0, value=20.0)
    with c3:
        insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0)
    with c4:
        dpf = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5)
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
    if st.button("Run educational demo"):
        row = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]], columns=features)
        row = row.replace(0, np.nan)
        row_i = imputer.transform(row)
        probability = float(model.predict_proba(row_i)[0][1])
        st.metric("Model-estimated positive-class probability", f"{probability:.1%}")
        st.write("This is a model score for a dataset label, not a personal medical risk estimate or diagnosis.")
        st.progress(probability)
        st.info("For any health concern, discuss appropriate testing and interpretation with a qualified healthcare professional.")

with tab2:
    st.subheader("Held-out test-set metrics")
    cols = st.columns(4)
    for col, (name, value) in zip(cols, [(k,v) for k,v in metrics.items() if k != "Confusion matrix"]):
        col.metric(name, f"{value:.3f}")
    st.write("Confusion matrix (rows = actual class, columns = predicted class):")
    st.dataframe(pd.DataFrame(metrics["Confusion matrix"], index=["Actual 0","Actual 1"], columns=["Predicted 0","Predicted 1"]))
    st.caption("Metrics depend on dataset version, preprocessing, and the random train/test split. Accuracy alone is not enough to assess a health-related classifier.")

with tab3:
    st.subheader("Dataset summary")
    st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    st.dataframe(df.describe().round(2))
    st.bar_chart(df["Outcome"].value_counts().sort_index())
    st.caption("The commonly used Pima dataset has known population and sampling limitations; results may not generalize to other populations.")
