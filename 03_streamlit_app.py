import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Auto-Deal-Hunter Live-Test", page_icon="🚗", layout="centered")

@st.cache_resource
def load_assets():
    # Lädt das Log-Modell (falls vorhanden), sonst das Standard-Modell
    try:
        model = joblib.load("xgboost_log_model.pkl")
        cols = joblib.load("model_log_columns.pkl")
        is_log = True
    except FileNotFoundError:
        model = joblib.load("xgboost_car_model.pkl")
        cols = joblib.load("model_columns.pkl")
        is_log = False
        
    df = pd.read_csv("cleaned_cars_data.csv")
    model_list = sorted(df['Marke_Modell'].dropna().unique())
    fuel_list = sorted(df['Kraftstoff'].dropna().unique())
    trans_list = sorted(df['Getriebe'].dropna().unique())
    return model, cols, is_log, model_list, fuel_list, trans_list

model, model_columns, is_log, model_list, fuel_list, trans_list = load_assets()

st.title("🚗 Auto-Deal-Hunter: Live-Prüfstand")
st.write("Gib ein echtes Inserat von **Mobile.de / AutoScout24** oder eigene Testdaten ein, um das Modell auf Realitätsnähe und Overfitting zu prüfen.")

# --- EINGABEFELDER ---
col1, col2 = st.columns(2)

with col1:
    marke_modell = st.selectbox("Marke & Modell (aus Datensatz)", model_list)
    baujahr = st.number_input("Baujahr", min_value=1995, max_value=2024, value=2012, step=1)
    km = st.number_input("Kilometerstand (km)", min_value=500, max_value=500000, value=145000, step=5000)
    ps = st.number_input("Leistung (PS)", min_value=60, max_value=650, value=170, step=10)

with col2:
    kraftstoff = st.selectbox("Kraftstoff", fuel_list)
    getriebe = st.selectbox("Getriebe", trans_list)
    inserat_preis = st.number_input("Inseratspreis auf Mobile.de (€) [Optional]", min_value=0, max_value=150000, value=8500, step=500)

beschreibung = st.text_area(
    "Beschreibungstext aus dem Inserat reinkopieren:",
    "Gepflegtes Fahrzeug, Scheckheftgepflegt, TÜV neu, unfallfrei."
)

# --- NLP-SCORE BERECHNEN ---
positiv_words = ['scheckheft', 'tüv neu', '1. hand', 'garagenwagen', 'unfallfrei', 'vollausstattung', 'schadenfrei']
negativ_words = ['bastler', 'export', 'rost', 'ruckelt', 'motorschaden', 'getriebeschaden', 'unfallwagen', 'motorkontrollleuchte', 'defekt']

text_lower = beschreibung.lower()
pos_score = sum(1 for w in positiv_words if w in text_lower)
neg_score = sum(1 for w in negativ_words if w in text_lower)

st.caption(f"🔍 **Erkannte Text-Signale:** Positiv-Score = `{pos_score}` | Negativ-Score = `{neg_score}`")

# --- VORHERSAGE BERECHNEN ---
if st.button("💰 Marktwert jetzt berechnen", type="primary"):
    alter = max(1, 2024 - baujahr)
    km_pro_jahr = km / alter
    
    # Eingabe-Tabelle bauen
    input_df = pd.DataFrame([{
        'Marke_Modell': marke_modell,
        'Baujahr': baujahr,
        'Kilometerstand': km,
        'KM_pro_Jahr': km_pro_jahr,
        'Leistung_PS': ps,
        'Kraftstoff': kraftstoff,
        'Getriebe': getriebe,
        'Positiv_Score': pos_score,
        'Negativ_Score': neg_score
    }])
    
    # One-Hot-Encoding exakt an die Trainings-Spalten anpassen
    input_encoded = pd.get_dummies(input_df)
    input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
    
    # Preis schätzen
    raw_pred = model.predict(input_encoded)[0]
    geschaetzter_preis = np.expm1(raw_pred) if is_log else raw_pred
    
    st.subheader(f"Geschätzter Marktwert (KI): **{geschaetzter_preis:,.0f} €**")
    
    if inserat_preis > 0:
        differenz = geschaetzter_preis - inserat_preis
        prozent = (differenz / geschaetzter_preis) * 100
        
        if differenz > 1000:
            st.success(f"🔥 **Guter Deal!** Das Inserat ({inserat_preis:,.0f} €) liegt **{differenz:,.0f} € ({prozent:.1f} %)** unter dem geschätzten Marktwert.")
        elif differenz < -1000:
            st.error(f"⚠️ **Zu teuer!** Das Inserat ({inserat_preis:,.0f} €) liegt **{abs(differenz):,.0f} € ({abs(prozent):.1f} %)** über dem geschätzten Marktwert.")
        else:
            st.info(f"✅ **Fairer Marktpreis!** Das Inserat weicht nur um {abs(differenz):,.0f} € von der KI-Schätzung ab.")
