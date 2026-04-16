# Heart Disease Prediction System

Complete end-to-end machine learning project using the UCI-style heart disease dataset with:

- Data download and preprocessing
- EDA and visual reporting
- Multi-model training and evaluation
- Hyperparameter tuning
- Saved production model artifact
- Interactive Streamlit dashboard

## Project Structure

```text
.
|-- app.py
|-- requirements.txt
|-- data/
|-- models/
|-- notebooks/
|-- reports/
`-- src/
    |-- config.py
    |-- data.py
    |-- modeling.py
    |-- train.py
    `-- visualization.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Models

```bash
python -m src.train
```

Outputs:
- `models/heart_disease_best_model.joblib`
- performance metrics and plots in `reports/`

## Run Streamlit App

```bash
streamlit run app.py
```

## Notes

- Missing values are handled with `SimpleImputer`.
- Categorical features use one-hot encoding.
- Numeric features are scaled with `StandardScaler`.
- Models compared: Logistic Regression, Decision Tree, Random Forest, SVM, KNN.
- Hyperparameter tuning uses `RandomizedSearchCV`.
