import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Auto-Deal-Hunter Live-Test", page_icon="🚗", layout="centered")
# Sidebar-Navigation auf Smartphones größer und leichter klickbar machen
st.markdown("""
<style>

[data-testid="stSidebar"] [role="radiogroup"] label {
    min-height: 38px;
    padding: 10px 8px;
    cursor: pointer;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 16px !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    transform: scale(1.2);
}

</style>
""", unsafe_allow_html=True)

Reference_Year = 2024
@st.cache_resource
def load_assets():
    # Alle vier Vergleichsmodelle verwenden dieselben Eingabespalten
    model_columns = joblib.load("model_columns.pkl")

    models = {
        "Lineare Regression": {
            "model": joblib.load("linear_model.pkl"),
            "columns": model_columns,
            "is_log": False
        },

        "Lineare Regression (Log-Target)": {
            "model": joblib.load("linear_log_model.pkl"),
            "columns": model_columns,
            "is_log": True
        },

        "XGBoost Standard": {
            "model": joblib.load("xgboost_standard_model.pkl"),
            "columns": model_columns,
            "is_log": False
        }
    }

    df = pd.read_csv("cleaned_cars_data.csv")

    fuel_list = sorted(
        df["Kraftstoff"].dropna().unique()
    )

    trans_list = sorted(
        df["Getriebe"].dropna().unique()
    )

    return models, df, fuel_list, trans_list

models, df, fuel_list, trans_list = load_assets()

seite = st.sidebar.radio(
    "Navigation",
    [
        "🚗 Preisprognose",
        "📊 Modellvergleich",
        "🔍 Einflussfaktoren"
    ]
)

if seite == "🚗 Preisprognose":
    st.title("🚗 Auto-Deal-Hunter")

    st.write(
    """
        Schätze den Preis eines Gebrauchtwagens anhand seiner Fahrzeugdaten
        und Inseratsbeschreibung. Wähle aus verschiedenen trainierten
        Regressionsmodellen und vergleiche deren Prognosen.
    """
    )
    ausgewaehltes_modell = st.selectbox(
    "Vorhersagemodell auswählen",
    [
        "Lineare Regression",
        "Lineare Regression (Log-Target)",
        "XGBoost Standard",
    ],
    index=2,
    help=(
        "Das ausgewählte Modell wird für die Preisprognose verwendet. "
        "Dadurch können die Ergebnisse verschiedener Modellvarianten "
        "direkt miteinander verglichen werden."
    )
    )

    model_config = models[ausgewaehltes_modell]

    model = model_config["model"]
    model_columns = model_config["columns"]
    is_log = model_config["is_log"]
    # --- EINGABEFELDER ---
    col1, col2 = st.columns(2)

    with col1:
        brand_list = sorted(df['brand'].dropna().unique())

        selected_brand = st.selectbox(
            "Hersteller",
            brand_list
        )

        available_models = sorted(
            df.loc[df['brand'] == selected_brand, 'model']
            .dropna()
            .unique()
        )

        selected_model = st.selectbox(
            "Modell",
            available_models
        )

        # Exakten Marke_Modell-Wert aus Trainingsdaten holen
        matching_rows = df[
            (df['brand'] == selected_brand) &
            (df['model'] == selected_model)
        ]

        marke_modell = matching_rows['Marke_Modell'].iloc[0]
        baujahr = st.number_input("Baujahr",min_value=1995,max_value=2023,value=2012,step=1)
        km = st.number_input("Kilometerstand (km)",min_value=0,max_value=450000,value=145000,step=5000)
        ps = st.number_input("Leistung (PS)",min_value=60,max_value=600,value=170,step=10)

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
    erkannte_positive = [
        wort for wort in positiv_words
        if wort in text_lower
    ]

    erkannte_negative = [
        wort for wort in negativ_words
        if wort in text_lower
    ]

    pos_score = len(erkannte_positive)
    neg_score = len(erkannte_negative)
    with st.expander("🔍 Erkannte Merkmale aus dem Inserat"):
        nlp_col1, nlp_col2 = st.columns(2)

        with nlp_col1:
            st.write(f"**Positive Merkmale ({pos_score})**")

            if erkannte_positive:
                for wort in erkannte_positive:
                    st.write(f"✅ {wort}")
            else:
                st.write("Keine positiven Merkmale erkannt.")

        with nlp_col2:
            st.write(f"**Negative Merkmale ({neg_score})**")

            if erkannte_negative:
                for wort in erkannte_negative:
                    st.write(f"⚠️ {wort}")
            else:
                st.write("Keine negativen Merkmale erkannt.")

    # --- VORHERSAGE BERECHNEN ---
    if st.button("Marktwert jetzt berechnen", type="primary"):
        alter = max(1, Reference_Year - baujahr)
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
    
        st.divider()
        anzeige_modell = selected_model

        if selected_brand.lower() == "volkswagen":
            anzeige_modell = anzeige_modell.replace("Volkswagen ", "").replace("volkswagen ", "")
        st.subheader("📊 Ergebnis der Preisprognose")

        st.markdown(
            f"""
            ### {selected_brand} {anzeige_modell}
            **{baujahr}** · **{km:,.0f} km** · **{ps} PS** · **{kraftstoff}** · **{getriebe}**
            """
        )
        st.caption(
            f"Verwendetes Vorhersagemodell: **{ausgewaehltes_modell}**"
        )

        # Vergleich berechnen
        if inserat_preis > 0:
            differenz = geschaetzter_preis - inserat_preis
            prozent = (differenz / geschaetzter_preis) * 100

        # Kennzahlen
        result_col1, result_col2, result_col3 = st.columns(3)

        with result_col1:
            st.metric(
                "Modellbasierte Preisschätzung",
                f"{geschaetzter_preis:,.0f} €"
            )

        with result_col2:
            if inserat_preis > 0:
                st.metric(
                    "Inseratspreis",
                    f"{inserat_preis:,.0f} €"
                )
            else:
                st.metric(
                    "Inseratspreis",
                    "Nicht angegeben"
                )

        with result_col3:
            if inserat_preis > 0:
                st.metric(
                    "Abweichung",
                    f"{abs(differenz):,.0f} €",
                    delta=f"{prozent:.1f} %"
                )
            else:
                st.metric(
                    "Abweichung",
                    "–"
                )

        # Interpretation
        if inserat_preis > 0:

            if differenz > 1000:
                st.success(
                    f"**Preis unter der Modellschätzung!** "
                    f"Das Inserat ({inserat_preis:,.0f} €) liegt "
                    f"**{abs(differenz):,.0f} € ({abs(prozent):.1f} %)** "
                    f"unter der modellbasierten Preisschätzung."
                )

            elif differenz < -1000:
                st.warning(
                    f"**Preis über der Modellschätzung!** "
                    f"Das Inserat ({inserat_preis:,.0f} €) liegt "
                    f"**{abs(differenz):,.0f} € ({abs(prozent):.1f} %)** "
                    f"über der modellbasierten Preisschätzung."
                )

            else:
                st.info(
                    f"**Preis nahe an der Modellschätzung!** "
                    f"Das Inserat weicht um **{abs(differenz):,.0f} €** "
                    f"von der modellbasierten Preisschätzung ab."
                )

        # Methodischer Hinweis
        st.caption(
            """
            Die Preisschätzung basiert auf dem Preisniveau und den Fahrzeugdaten
            des verwendeten Datensatzes bis 2023. Marktveränderungen nach diesem
            Zeitraum werden vom Modell nicht automatisch berücksichtigt.
            """
        )
elif seite == "📊 Modellvergleich":
    st.title("📊 Modellvergleich")

    st.write(
        """
        Zur Bewertung der Preisprognose wurden verschiedene
        Machine-Learning-Modelle miteinander verglichen.
        Dabei werden unter anderem der durchschnittliche absolute Fehler
        (MAE) sowie der R²-Wert betrachtet.
        """
    )

    st.subheader("Durchschnittlicher absoluter Fehler (MAE)")

    st.image(
        "modell_vergleich_mae.png",
        caption="Vergleich des Mean Absolute Error (MAE) der untersuchten Modelle",
        use_container_width=True
    )

    st.info(
        """
        Der Mean Absolute Error (MAE) gibt an, um wie viele Euro die
        vorhergesagten Fahrzeugpreise durchschnittlich von den tatsächlichen
        Preisen abweichen. Ein niedrigerer MAE ist daher besser.
        """
    )

    st.subheader("R²: Training vs. Test")

    st.image(
        "modell_vergleich_r2.png",
        caption="Vergleich des R² auf Trainings- und Testdaten",
        use_container_width=True
    )

    st.info(
        """
        Der R²-Wert beschreibt, wie viel der Varianz der Fahrzeugpreise
        durch das jeweilige Modell erklärt werden kann. Der Vergleich zwischen
        Trainings- und Testdaten hilft außerdem dabei, mögliche Hinweise auf
        Overfitting zu erkennen.
        """
    )
elif seite == "🔍 Einflussfaktoren":
    st.title("🔍 Einflussfaktoren auf den Fahrzeugpreis")

    st.write(
        """
        Die folgenden Diagramme zeigen, welche Merkmale das XGBoost-Modell
        bei der Preisbestimmung der verschiedenen Fahrzeuggruppen besonders
        stark berücksichtigt.
        """
    )

    fahrzeug = st.selectbox(
        "Fahrzeuggruppe auswählen",
        [
            "Audi A4",
            "BMW 5er",
            "Mercedes E-Klasse",
            "VW Golf",
            "VW Passat"
        ]
    )

    graph_files = {
        "Audi A4": "einfluss_audi_a4.png",
        "BMW 5er": "einfluss_bmw_5er.png",
        "Mercedes E-Klasse": "einfluss_eklasse.png",
        "VW Golf": "einfluss_vw_golf.png",
        "VW Passat": "einfluss_vw_passat.png"
    }

    st.subheader(f"Wichtigste Preisfaktoren: {fahrzeug}")

    st.image(
        graph_files[fahrzeug],
        caption=f"XGBoost Feature Importance für {fahrzeug}",
        use_container_width=True
    )

    st.info(
        """
        Die Feature Importance beschreibt, wie stark ein Merkmal vom
        XGBoost-Modell für die Preisprognose verwendet wird.

        Eine hohe Wichtigkeit bedeutet jedoch nicht automatisch, dass das
        Merkmal den Fahrzeugpreis erhöht. Die Feature Importance zeigt
        zunächst nur, wie relevant das Merkmal für die Entscheidungen des
        Modells ist.
        """
    )

