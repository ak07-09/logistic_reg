import pandas as pd
import streamlit as st
import joblib

import matplotlib.pyplot as plt

model=joblib.load(
    "models/logistic_regression.pkl"
)

df=pd.read_csv(
    "data/diabetes.csv"
)

st.set_page_config(
    page_title="Diabetes Prediction",
    layout="wide"
)

st.title("Diabetes Prediction System")

st.write(
    "Predict whether a patient has diabetes using Logistic Regression."
)

st.sidebar.header("Input")

glucose=st.sidebar.slider(
    "Glucose Level",
    0,
    200,
    120
)

pregnancies=st.sidebar.slider(
    "Pregnancies",
    0,
    15,
    1
)

bmi=st.sidebar.slider(
    "BMI",
    0.0,
    50.0,
    25.0
)

age=st.sidebar.slider(
    "Age",
    1,
    100,
    30
)

sample=pd.DataFrame({
    "Pregnancies":[pregnancies],
    "Glucose":[glucose],
    "BloodPressure":[70],
    "SkinThickness":[20],
    "Insulin":[80],
    "BMI":[bmi],
    "DiabetesPedigreeFunction":[0.5],
    "Age":[age]
})

if st.button("Predict"):

    prediction=model.predict(sample)[0]

    probability=model.predict_proba(sample)[0][1]

    st.subheader("Prediction Result")

    if prediction==1:
        st.error("Patient is likely to have Diabetes")
    else:
        st.success("Patient is unlikely to have Diabetes")

    st.subheader("Diabetes Probability")

    st.progress(float(probability))

    st.write(
        f"Probability: {probability:.2f}"
    )

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.subheader("Diabetes Distribution")

fig,ax=plt.subplots()

df["Outcome"].value_counts().plot(
    kind="bar",
    ax=ax
)

plt.xlabel("Outcome")
plt.ylabel("Count")

st.pyplot(fig)

st.subheader("Glucose Distribution")

fig,ax=plt.subplots()

ax.hist(df["Glucose"])

plt.xlabel("Glucose")
plt.ylabel("Frequency")

st.pyplot(fig)

st.subheader("Correlation Heatmap")

fig,ax=plt.subplots(figsize=(10,6))

corr=df.corr()

heatmap=ax.imshow(corr)

ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))

ax.set_xticklabels(
    corr.columns,
    rotation=90
)

ax.set_yticklabels(corr.columns)

fig.colorbar(heatmap)

st.pyplot(fig)