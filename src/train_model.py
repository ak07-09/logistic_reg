import os
import joblib

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from data_preprocessing import (
    load_data,
    clean_data,
    prepare_data
)

DATA_PATH="data/diabetes.csv"

df=load_data(DATA_PATH)

df=clean_data(df)

X_train,X_test,y_train,y_test,preprocessor=prepare_data(df)

model=Pipeline([
    ("preprocessor",preprocessor),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )
])

model.fit(X_train,y_train)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/logistic_regression.pkl"
)

print(
    "Train Accuracy:",
    model.score(X_train,y_train)
)

print(
    "Test Accuracy:",
    model.score(X_test,y_test)
)

print("Model Saved Successfully")