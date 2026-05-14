import streamlit as st
import random

st.title("Modelo ML - Logistic Regression")

valor1 = st.number_input("Valor 1")
valor2 = st.number_input("Valor 2")

if st.button("Predecir"):

    pred = random.choice([0, 1])

    st.success(f"Predicción: {pred}")
