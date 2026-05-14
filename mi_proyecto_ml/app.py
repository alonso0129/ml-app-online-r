import streamlit as st
import pickle
import numpy as np
import os

# obtener ruta actual
BASE_DIR = os.path.dirname(__file__)

# ruta del modelo
modelo_path = os.path.join(BASE_DIR, "modelo_lr.pkl")

# cargar modelo
with open(modelo_path, "rb") as f:
    modelo_lr = pickle.load(f)

st.title("Modelo ML - Logistic Regression")

valor1 = st.number_input("Valor 1")
valor2 = st.number_input("Valor 2")

if st.button("Predecir"):

    datos = np.array([[valor1, valor2]])

    pred = modelo_lr.predict(datos)

    st.success(f"Predicción: {pred[0]}")
