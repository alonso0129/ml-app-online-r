import streamlit as st
import pickle
import numpy as np

# cargar modelo Logistic Regression
with open("modelo_lr.pkl", "rb") as f:
    modelo_lr = pickle.load(f)

st.title("Modelo ML - Logistic Regression")

valor1 = st.number_input("Valor 1")
valor2 = st.number_input("Valor 2")

if st.button("Predecir"):

    datos = np.array([[valor1, valor2]])

    pred = modelo_lr.predict(datos)

    st.success(f"Predicción: {pred[0]}")
