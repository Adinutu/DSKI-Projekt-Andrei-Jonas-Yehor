import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # WICHTIG: Verhindert, dass Pop-up-Fenster dein Programm blockieren!
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
import xgboost as xgb

Reference_Year = 2024
print("=== STARTE AUTO-DEAL-HUNTER PIPELINE ===", flush=True)

# Prüfen, ob wir direkt die schnelle cleaned_cars_data.csv nutzen können
use_cleaned = False
if os.path.exists("cleaned_cars_data.csv"):
    df_check = pd.read_csv("cleaned_cars_data.csv", nrows=5)
    if 'Getriebe' in df_check.columns:
        use_cleaned = True

if use_cleaned:
    print("Lade direkt 'cleaned_cars_data.csv' (Schnellstart)...", flush=True)
    df = pd.read_csv("cleaned_cars_data.csv")
    # Sicherheitshalber Grenzen sicherstellen
    for col in ['Baujahr', 'Preis_Euro', 'Kilometerstand', 'Leistung_PS']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['Preis_Euro', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Getriebe'])
    df = df[(df['Baujahr'] >= 1995) & (df['Baujahr'] <= 2023)]
    df = df[(df['Preis_Euro'] >= 500) & (df['Preis_Euro'] <= 90000)]
    df = df[(df['Kilometerstand'] >= 0) & (df['Kilometerstand'] <= 450000)]
    df = df[(df['Leistung_PS'] >= 60) & (df['Leistung_PS'] <= 600)]
    print(f"Geladene saubere Autos: {len(df)}", flush=True)
else:
    print("Erstelle 'cleaned_cars_data.csv' neu aus 'data.csv' (inkl. Getriebe)...", flush=True)
    df = pd.read_csv("data.csv")
    df = df.rename(columns={
        'offer_description': 'Beschreibung',
        'price_in_euro': 'Preis_Euro',
        'year': 'Baujahr',
        'mileage_in_km': 'Kilometerstand',
        'power_ps': 'Leistung_PS',
        'fuel_type': 'Kraftstoff',
        'transmission_type': 'Getriebe'
    })
    df['Marke_Modell'] = df['brand'] + ' ' + df['model']
    mm = df['Marke_Modell'].astype(str).str.lower()

    cond_vw = mm.str.contains('volkswagen|vw', regex=True) & mm.str.contains('golf|passat', regex=True)
    cond_audi = mm.str.contains('audi', regex=True) & mm.str.contains(r'\ba4\b', regex=True)
    cond_bmw = mm.str.contains('bmw', regex=True) & mm.str.contains(r'5er|5 series|\b5[0-9]{2}', regex=True)
    cond_mb = mm.str.contains('mercedes', regex=True) & mm.str.contains(r'e-klasse|e klasse|e-class|\be\s?-?[0-9]{2,3}\b|w211|w212', regex=True)

    df = df[cond_vw | cond_audi | cond_bmw | cond_mb]

    for col in ['Baujahr', 'Preis_Euro', 'Kilometerstand', 'Leistung_PS']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=['Preis_Euro', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Getriebe'])
    df = df[(df['Baujahr'] >= 1995) & (df['Baujahr'] <= 2023)]
    df = df[(df['Preis_Euro'] >= 500) & (df['Preis_Euro'] <= 90000)]
    df = df[(df['Kilometerstand'] >= 0) & (df['Kilometerstand'] <= 450000)]
    df = df[(df['Leistung_PS'] >= 60) & (df['Leistung_PS'] <= 600)]

    positiv_words = ['scheckheft', 'tüv neu', '1. hand', 'garagenwagen', 'unfallfrei', 'vollausstattung', 'schadenfrei']
    negativ_words = ['bastler', 'export', 'rost', 'ruckelt', 'motorschaden', 'getriebeschaden', 'unfallwagen', 'motorkontrollleuchte', 'defekt']

    print("Berechne NLP-Scores...", flush=True)
    df['Positiv_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in positiv_words if w in str(x)))
    df['Negativ_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in negativ_words if w in str(x)))

    df.to_csv("cleaned_cars_data.csv", index=False)
    print(f"Gespeichert als 'cleaned_cars_data.csv' ({len(df)} Autos)!", flush=True)
    
# =====================================================================
# UNGÜLTIGE KRAFTSTOFFWERTE ENTFERNEN
# =====================================================================

gueltige_kraftstoffe = [
    "Petrol",
    "Diesel",
    "Hybrid",
    "Electric",
    "Diesel Hybrid",
    "LPG",
    "CNG",
    "Other",
    "Unknown"
]

anzahl_vorher = len(df)

df = df[df["Kraftstoff"].isin(gueltige_kraftstoffe)].copy()

entfernte_zeilen = anzahl_vorher - len(df)

print(
    f"Ungültige Kraftstoffwerte entfernt: {entfernte_zeilen}",
    flush=True
)

print(
    f"Verwendete Kraftstoffarten: "
    f"{sorted(df['Kraftstoff'].unique().tolist())}",
    flush=True
)

# Bereinigte Datei mit den gefilterten Daten überschreiben
df.to_csv("cleaned_cars_data.csv", index=False)

print(
    f"Final bereinigte Daten gespeichert: {len(df)} Autos",
    flush=True
)

# =====================================================================
# MACHINE LEARNING: MODELL-VERGLEICH & TUNING
# =====================================================================
print("\nStarte Machine Learning Modellvergleich...", flush=True)

y = df['Preis_Euro']
features = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Getriebe', 'Positiv_Score', 'Negativ_Score']
X = pd.get_dummies(df[features], columns=['Marke_Modell', 'Kraftstoff', 'Getriebe'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Dummy (Baseline)": DummyRegressor(strategy="mean"),
    "Linear": LinearRegression(),
    "Linear (log)": LinearRegression(),
    "XGBoost (Standard)": xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1)
}

ergebnisse = []
bestes_modell = None

# Dateinamen für die Modelle, die in Streamlit auswählbar sein sollen
model_files = {
    "Linear": "linear_model.pkl",
    "Linear (log)": "linear_log_model.pkl",
    "XGBoost (Standard)": "xgboost_standard_model.pkl",
}

for name, model in models.items():
    print(f" -> Trainiere {name}...", flush=True)
    start_time = time.time()

    # Log-Target Linear Regression
    if name == "Linear (log)":
        y_train_log = np.log1p(y_train)

        model.fit(X_train, y_train_log)

        preds = np.expm1(model.predict(X_test))
        train_preds = np.expm1(model.predict(X_train))

        # Negative Preise verhindern
        preds = np.maximum(preds, 0)
        train_preds = np.maximum(train_preds, 0)

    else:
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        train_preds = model.predict(X_train)

    # Modell für die spätere Verwendung in Streamlit speichern
    if name in model_files:
        joblib.dump(model, model_files[name])
        print(
            f"    Gespeichert als: {model_files[name]}",
            flush=True
        )

    dauer = time.time() - start_time

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2_test = max(0, r2_score(y_test, preds) * 100)
    r2_train = max(0, r2_score(y_train, train_preds) * 100)

    ergebnisse.append({
        "Modell": name,
        "MAE (€)": round(mae, 2),
        "RMSE (€)": round(rmse, 2),
        "R2 Test (%)": round(r2_test, 2),
        "R2 Train (%)": round(r2_train, 2),
        "Zeit (Sek)": round(dauer, 2)
    })

    if "Tuned" in name:
        bestes_modell = model

results_df = pd.DataFrame(ergebnisse)
print("\n=========================================================================================")
print("   ERGEBNISTABELLE FÜR DEINE AUSARBEITUNG (BAUJAHR 1995-2023, PREIS 500-90.000 €)")
print("=========================================================================================")
print(results_df.to_string(index=False))
print("=========================================================================================\n", flush=True)

joblib.dump(bestes_modell, "xgboost_car_model.pkl")
joblib.dump(list(X.columns), "model_columns.pkl")


# =====================================================================
# GRAFIKEN GENERIEREN
# =====================================================================
print("Erstelle Vergleichs-Diagramme...", flush=True)

# Grafik 1: MAE
plt.figure(figsize=(10, 6))
bars = plt.bar(results_df["Modell"], results_df["MAE (€)"], color=['#95a5a6', '#3498db', '#f39c12', '#2ecc71', '#1abc9c'])
plt.title("Modellvergleich: Durchschnittlicher Fehler (MAE in Euro) – Niedriger ist besser", fontsize=13)
plt.ylabel("Fehler in Euro (€)", fontsize=11)
plt.grid(axis='y', linestyle='--', alpha=0.7)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 150, f"{yval:.0f} €", ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig("modell_vergleich_mae.png", dpi=300)
plt.close()

# Grafik 2: R2
x_pos = np.arange(len(results_df["Modell"]))
width = 0.35
plt.figure(figsize=(10, 6))
plt.bar(x_pos - width/2, results_df["R2 Train (%)"], width, label='Training R² (%)', color='#34495e')
plt.bar(x_pos + width/2, results_df["R2 Test (%)"], width, label='Test R² (%) (Ungesehene Daten)', color='#2ecc71')
plt.xticks(x_pos, results_df["Modell"])
plt.ylabel("Genauigkeit R² (%)", fontsize=11)
plt.title("Modellvergleich: Erklärte Varianz (R²) & Overfitting-Check (Train vs. Test)", fontsize=13)
plt.ylim(0, 108)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig("modell_vergleich_r2.png", dpi=300)
plt.close()

# Grafik 3-7: Einzelne Automodelle
print("Erstelle Kriterien-Diagramme für alle 5 Automodelle...", flush=True)
mm_clean = df['Marke_Modell'].astype(str).str.lower()

auto_configs = [
    ("Audi A4", mm_clean.str.contains('audi') & mm_clean.str.contains(r'\ba4\b', regex=True), "#1f77b4", "einfluss_audi_a4.png"),
    ("Mercedes E-Klasse", mm_clean.str.contains('mercedes') & mm_clean.str.contains(r'e-klasse|e klasse|e-class|\be\s?-?[0-9]{2,3}\b|w211|w212', regex=True), "#2b3e50", "einfluss_eklasse.png"),
    ("BMW 5er", mm_clean.str.contains('bmw') & mm_clean.str.contains(r'5er|5 series|\b5[0-9]{2}', regex=True), "#0066b1", "einfluss_bmw_5er.png"),
    ("VW Golf", mm_clean.str.contains('volkswagen|vw') & mm_clean.str.contains('golf'), "#001e50", "einfluss_vw_golf.png"),
    ("VW Passat", mm_clean.str.contains('volkswagen|vw') & mm_clean.str.contains('passat'), "#008080", "einfluss_vw_passat.png")
]

einzel_features = ['Baujahr', 'Kilometerstand', 'Leistung_PS', 'Positiv_Score', 'Negativ_Score', 'Kraftstoff', 'Getriebe']

for auto_name, cond, farbe, dateiname in auto_configs:
    sub_df = df[cond]
    X_sub = pd.get_dummies(sub_df[einzel_features], columns=['Kraftstoff', 'Getriebe'])
    y_sub = sub_df['Preis_Euro']
    
    m_sub = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    m_sub.fit(X_sub, y_sub)
    
    imp = pd.Series(m_sub.feature_importances_, index=X_sub.columns).sort_values(ascending=True).tail(10)
    
    plt.figure(figsize=(10, 6))
    imp.plot(kind='barh', color=farbe)
    plt.title(f"Top-Kriterien für den Preis: {auto_name} (n={len(sub_df)} Autos)", fontsize=13)
    plt.xlabel("Relative Wichtigkeit (XGBoost Feature Importance)", fontsize=11)
    plt.ylabel("Kriterium", fontsize=11)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(dateiname, dpi=300)
    plt.close()
    print(f" -> Gespeichert: {dateiname} ({len(sub_df)} Fahrzeuge)", flush=True)

# 1. Neues Feature: Kilometer pro Jahr (erkennt Sammlerautos wie 2003 mit 30.000 km!)
alter = Reference_Year - df['Baujahr']
df['KM_pro_Jahr'] = df['Kilometerstand'] / alter

features = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'KM_pro_Jahr', 'Leistung_PS', 'Kraftstoff', 'Getriebe', 'Positiv_Score', 'Negativ_Score']
X = pd.get_dummies(df[features], columns=['Marke_Modell', 'Kraftstoff', 'Getriebe'])
y = df['Preis_Euro']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Trick für faire W211-Preise: Wir trainieren auf dem Logarithmus des Preises (optimiert prozentualen Fehler!)
y_train_log = np.log1p(y_train)

model = xgb.XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=8, random_state=42, n_jobs=-1)
model.fit(X_train, y_train_log)

# Vorhersage zurück in normale Euro umrechnen (np.expm1)
preds = np.expm1(model.predict(X_test))

# 3. Getrennte Auswertung: Günstige Autos (z.B. W211 bis 10.000 €) vs. Gesamtmarkt
mask_w211_preis = y_test <= 10000
mae_gunstig = mean_absolute_error(y_test[mask_w211_preis], preds[mask_w211_preis])
mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

print(f"Durchschnittlicher Fehler über ALLE Autos (bis 90.000 €): {mean_absolute_error(y_test, preds):.2f} €")
print(f"Durchschnittlicher Fehler bei Autos unter 10.000 € (z.B. W211): {mae_gunstig:.2f} €")
print(f"Durchschnittlicher PROZENTUALER Fehler (MAPE): {mape:.2f} %")

print("\nFERTIG! Alle 7 Grafiken und das Modell liegen im Ordner.", flush=True)

# Speichert das finale Log-Modell und die exakten Spaltennamen für den Live-Test
joblib.dump(model, "xgboost_log_model.pkl")
joblib.dump(list(X.columns), "model_log_columns.pkl")
print("Log-Modell für den Live-Tester gespeichert!")

# Für jede Spalte in X legen wir fest:
#  1 = Preis muss mit diesem Wert steigen (Baujahr, PS, Positiv_Score)
# -1 = Preis muss mit diesem Wert fallen (Kilometerstand, KM_pro_Jahr, Negativ_Score)
#  0 = keine feste Richtung (Marke, Kraftstoff, Getriebe)
constraints = []
for col in X.columns:
    if col in ['Baujahr', 'Leistung_PS', 'Positiv_Score']:
        constraints.append(1)
    elif col in ['Kilometerstand', 'KM_pro_Jahr', 'Negativ_Score']:
        constraints.append(-1)
    else:
        constraints.append(0)