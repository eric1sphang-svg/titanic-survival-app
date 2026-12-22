# app.py: run with  streamlit run app.py
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent

st.set_page_config(page_title="Titanic Survival", page_icon="🚢",
                   layout="wide")
st.title("Titanic Survival App 🚢")
st.write("Explore the Titanic data, then predict if a passenger **survived**.")

@st.cache_data
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


df = load_data()
st.dataframe(df, hide_index=True, height=250)

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.0%}")
col3.metric("Missing values", int(df.isna().sum().sum()))

tab_hist, tab_bar, tab_predict = st.tabs(
    ["Histogram", "Bar chart", "Predict survival"])

with tab_hist:
    st.plotly_chart(px.histogram(df, x="Age", nbins=30))
    explain(why="A histogram shows centre, spread and skew.",
            what=f"Median age = {df['Age'].median():.0f}, "
                 f"skewness = {df['Age'].skew():.2f}, "
                 f"{df['Age'].isna().sum()} ages are missing.",
            so_what="|skew| < 1: no transformation needed. "
                    "Missing ages are filled with the median.")

with tab_bar:
    rates = df.groupby("Sex")["Survived"].mean()
    st.plotly_chart(px.bar(rates.reset_index(), x="Sex", y="Survived",
                           color="Sex", text_auto=".0%"))
    explain(why="A bar chart compares the survival rate of two groups.",
            what=f"{rates['female']:.0%} of women survived, "
                 f"only {rates['male']:.0%} of men.",
            so_what="Clear gap between the groups: Sex is a useful feature.")

@st.cache_resource
def load_model():
    return joblib.load(HERE / "models" / "titanic.joblib")


def prepare(values, model):
    """Same steps as train_model.py: get_dummies, same columns."""
    X = pd.get_dummies(pd.DataFrame([values]), dtype=int)
    return X.reindex(columns=model.feature_names_in_, fill_value=0)


model = load_model()

with tab_predict:
    with st.form("titanic_form"):
        left, right = st.columns(2)
        pclass = left.selectbox("Ticket class (1 = first, 3 = third)",
                                [1, 2, 3], index=None)
        sex = right.selectbox("Sex", ["female", "male"], index=None)
        age = left.number_input("Age (years)", value=None)
        fare = right.number_input("Ticket fare (£)", value=None)
        sibsp = left.number_input("Siblings / spouses aboard", value=None)
        parch = right.number_input("Parents / children aboard", value=None)
        embarked = left.selectbox(
            "Port (C = Cherbourg, Q = Queenstown, S = Southampton)",
            ["C", "Q", "S"], index=None)
        submitted = st.form_submit_button("Predict survival")

    values = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
              "Parch": parch, "Fare": fare, "Embarked": embarked}
    ready = submitted and None not in values.values()

    if submitted and not ready:
        st.error("Please fill in every field.")
    if ready:
        X_new = prepare(values, model)
        prediction = model.predict(X_new)[0]
        if prediction == 1:
            st.success("Survived")
        else:
            st.success("Did not survive")
