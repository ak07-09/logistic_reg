import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("data/diabetes.csv")

plt.figure(figsize=(6,4))

sns.countplot(
    x="Outcome",
    data=df
)

plt.title("Diabetes Distribution")

plt.show()

plt.figure(figsize=(6,4))

sns.histplot(
    df["Age"],
    kde=True
)

plt.title("Age Distribution")

plt.show()

plt.figure(figsize=(6,4))

sns.histplot(
    df["BMI"],
    kde=True
)

plt.title("BMI Distribution")

plt.show()

plt.figure(figsize=(6,4))

sns.boxplot(
    x="Outcome",
    y="Glucose",
    data=df
)

plt.title("Glucose vs Outcome")

plt.show()

plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()