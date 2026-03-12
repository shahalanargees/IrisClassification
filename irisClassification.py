import pandas as pd
import streamlit as st
from pyexpat import features
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier


st.title("Iris Prediction App")
st.markdown("""
# *This App Predicts the Iris Flower Type*
""")

st.sidebar.header('User Input Parameters')


def UserInputFeatures():
    sepal_length = st.sidebar.slider('Sepal length', 4.2, 7.7, 5.2)
    sepal_width = st.sidebar.slider('Sepal width', 2.0, 4.4, 3.4)
    petal_length = st.sidebar.slider('Petal_length', 1.0, 6.9, 1.5)
    petal_width = st.sidebar.slider('Petal_width', 0.1, 2.5, 0.3)

    data = {
       'sepal_length': sepal_length,
       'sepal_width': sepal_width,
       'petal_length': petal_length,
       'petal_width': petal_width
    }

    features = pd.DataFrame(data, index=[0])

    return features
df = UserInputFeatures()

st.subheader('User Input Parameterespip freeze > requirements.txt')
st.write(df)

Iris = datasets.load_iris()
st.write(df)

Iris = datasets.load_iris()

X = Iris.data
y = Iris.target

clf = RandomForestClassifier()
clf.fit(X,y)

Prediction = clf.predict(df)

Prediction_proba = clf.predict_proba(df)
st.subheader("""
Class Labels and their Corresponding Index
""")
st.write(Iris.target_names)
st.subheader('Prediction Probability')

st.write(Prediction_proba)

st.write("""
# See You in the Next Project :smiley:
""")
