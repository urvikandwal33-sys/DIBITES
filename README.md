# Diabetes Prediction and Early Detection System
**Student:** Urvi | **Roll No.:** 59 | **Course:** BCA AI/ML

## Project purpose
A classroom machine-learning classification demo using the public Pima Indians Diabetes dataset format. It demonstrates data cleaning, missing-value imputation, model training, evaluation, and a Streamlit interface.

> Important: This is not a medical device and does not diagnose diabetes. The model output must not be used for personal health decisions. Use fictional/sample values in the demo.

## Windows setup
1. Install Python 3.10 or newer from https://www.python.org/downloads/ and enable “Add Python to PATH”.
2. Extract this ZIP into a folder.
3. Open Command Prompt in that folder.
4. Create a virtual environment:
   `python -m venv .venv`
5. Activate it:
   `.venv\Scripts\activate`
6. Install packages:
   `pip install -r requirements.txt`
7. Obtain a properly licensed copy of the Pima Indians Diabetes dataset in CSV format and save it as `data/diabetes.csv`. The expected columns are:
   `Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome`
   Values in Outcome should be 0 or 1. If you do not have a local file, the app attempts to fetch an OpenML dataset on first run (internet required); if its schema differs, use the expected CSV format above.
8. Run:
   `streamlit run app.py`
9. A browser tab should open with the application.

## Methodology
- Data: Pima Indians Diabetes dataset format.
- Cleaning: convert fields to numeric; treat zero measurements in selected clinical fields as missing.
- Imputation: median imputation learned only from training data.
- Split: stratified 80% training / 20% testing.
- Model: Random Forest classifier (200 trees, balanced class weights).
- Evaluation: accuracy, precision, recall, F1 score and confusion matrix.

## Limitations and ethics
- A dataset score is not a diagnosis or a calibrated personal risk.
- The historic Pima dataset represents a narrow population and has limited generalizability.
- Model metrics do not establish clinical safety or fairness.
- Do not collect, store, or upload real people's health details for this student demo.
- For a real health application, extensive clinical validation, privacy safeguards, regulatory review, and professional oversight would be required.

## Troubleshooting
- `python is not recognized`: reinstall Python and select Add Python to PATH.
- `streamlit is not recognized`: activate `.venv` and run `python -m pip install -r requirements.txt`.
- Dataset columns error: check spelling and order; use the exact nine column names listed above.
- OpenML download issue: use the local CSV option.
