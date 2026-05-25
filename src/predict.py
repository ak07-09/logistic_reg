import pandas as pd
import joblib

model=joblib.load(
    "models/logistic_regression.pkl"
)

glucose=float(input("Enter Glucose Level: "))

sample=pd.DataFrame({
    "Pregnancies":[1],
    "Glucose":[glucose],
    "BloodPressure":[70],
    "SkinThickness":[20],
    "Insulin":[80],
    "BMI":[25.0],
    "DiabetesPedigreeFunction":[0.5],
    "Age":[30]
})

prediction=model.predict(sample)[0]

probability=model.predict_proba(sample)[0][1]

print("Prediction:",prediction)

print(
    "Diabetes Probability:",
    probability
)