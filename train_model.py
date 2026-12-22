# train_model.py: run once with  python train_model.py
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

df = pd.read_csv(ROOT / "data" / "train.csv")
df = df.dropna(subset=["Embarked"])

X = pd.get_dummies(df[FEATURES], columns=["Sex", "Embarked"], dtype=int)
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

age_median = X_train["Age"].median()
X_train = X_train.fillna({"Age": age_median})
X_test = X_test.fillna({"Age": age_median})

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, ROOT / "models" / "titanic.joblib")
