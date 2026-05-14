
import streamlit as st
import pickle
import numpy as np

# cargar modelos
with open("modelo_rf.pkl", "rb") as f:
    modelo_rf = pickle.load(f)

with open("modelo_lr.pkl", "rb") as f:
    modelo_lr = pickle.load(f)

st.title("Comparación de Modelos ML")

valor1 = st.number_input("Valor 1")
valor2 = st.number_input("Valor 2")

modelo_seleccionado = st.selectbox(
    "Selecciona un modelo",
    ["Random Forest", "Logistic Regression"]
)

if st.button("Predecir"):

    datos = np.array([[valor1, valor2]])

    if modelo_seleccionado == "Random Forest":
        pred = modelo_rf.predict(datos)

    else:
        pred = modelo_lr.predict(datos)

    st.success(f"Predicción: {pred[0]}")
