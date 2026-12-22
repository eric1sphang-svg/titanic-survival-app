# Titanic Survival App

A Streamlit app that explores the Titanic passengers and predicts whether a
passenger would have survived.

## Data

`data/train.csv` from Kaggle, *Titanic - Machine Learning from Disaster*
(891 passengers).

## Model

`RandomForestClassifier` with the features Pclass, Sex, Age, SibSp, Parch,
Fare and Embarked. Missing ages are filled with the training set's median.

## Usage (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Links

https://github.com/eric1sphang-svg/titanic-survival-app
https://titanic-survival-app-eric.streamlit.app/
