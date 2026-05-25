import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def load_data(path):

    df=pd.read_csv(path)

    return df


def clean_data(df):

    df=df.drop_duplicates()

    return df


def prepare_data(df):

    X=df.drop("Outcome",axis=1)

    y=df["Outcome"]

    numerical_cols=X.columns.tolist()

    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    numeric_transformer=Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    preprocessor=ColumnTransformer([
        (
            "num",
            numeric_transformer,
            numerical_cols
        )
    ])

    return X_train,X_test,y_train,y_test,preprocessor