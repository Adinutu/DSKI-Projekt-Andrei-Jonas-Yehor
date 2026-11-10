import streamlit as st
import pandas as pd

st.title("🚗 Auto-Deal-Hunter: Marktwert-Rechner")
st.write("Wird dieser Wagen zu teuer angeboten oder ist es ein Schnäppchen?")

# Eingabefelder für die Präsentation
marke = st.selectbox("Marke & Modell", ["Mercedes E-Klasse", "BMW 5er", "Audi A4", "VW Passat", "VW Golf"])
baujahr = st.slider("Baujahr", 2000, 2023, 2010)
kilometer = st.number_input("Kilometerstand", min_value=0, max_value=500000, value=150000, step=10000)
beschreibung = st.text_area("Verkäufer-Beschreibung (optional)", "Top Zustand, TÜV neu, scheckheftgepflegt")

if st.button("Marktwert berechnen"):
    st.info("Hier wird das trainierte Modell geladen und der Preis berechnet...")
    # Hier kommt später euer model.predict() Aufruf rein!
    st.success(f"Geschätzter fairer Marktwert: 10.500 €")
    st.metric(label="Abweichung vom Inserat", value="- 500 €", delta="Schnäppchen!")
