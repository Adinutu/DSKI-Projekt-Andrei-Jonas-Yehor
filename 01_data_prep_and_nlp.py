import os
import time
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Verhindert blockierende Pop-up-Fenster
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

print("=== STARTE AUTO-DEAL-HUNTER PIPELINE ===", flush=True)

# 1. Prüfen, ob 'cleaned_cars_data.csv' (ungefiltert auf Basis der 5 Modelle) existiert
use_cleaned = False
if os.path.exists("cleaned_cars_data.csv"):
    df_check = pd.read_csv("cleaned_cars_data.csv", nrows=5)
    if 'Getriebe' in df_check.columns:
        use_cleaned = True

if use_cleaned:
    print("Lade vollständige 'cleaned_cars_data.csv'...", flush=True)
    df = pd.read_csv("cleaned_cars_data.csv")
else:
    print("Erstelle vollständige 'cleaned_cars_data.csv' aus 'data.csv' (inkl. Getriebe)...", flush=True)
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

    positiv_words = ['scheckheft', 'tüv neu', '1. hand', 'garagenwagen', 'unfallfrei', 'vollausstattung', 'schadenfrei']
    negativ_words = ['bastler', 'export', 'rost', 'ruckelt', 'motorschaden', 'getriebeschaden', 'unfallwagen', 'motorkontrollleuchte', 'defekt']

    print("Berechne NLP-Scores...", flush=True)
    df['Positiv_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in positiv_words if w in str(x)))
    df['Negativ_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in negativ_words if w in str(x)))

    # Speichert die GESAMTE Datei (inkl. Ausreißer für EDA)
    df.to_csv("cleaned_cars_data.csv", index=False)
    print(f"Vollständige Datei gespeichert ({len(df)} Autos)!", flush=True)

print(f"Datensätze in der Datei vor ML-Ausreißerbereinigung: {len(df)}", flush=True)


# =====================================================================
# 2. AUSREISSER-BEREINIGUNG NUR FÜR DAS MACHINE LEARNING (IM SPEICHER)
# =====================================================================
for col in ['Baujahr', 'Preis_Euro', 'Kilometerstand', 'Leistung_PS']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.dropna(subset=['Preis_Euro', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Getriebe'])

# Ausreißer für sauberes Modelltraining streichen (CSV auf Festplatte bleibt groß!)
df = df[(df['Baujahr'] >= 1995) & (df['Baujahr'] <= 2023)]
df = df[(df['Preis_Euro'] >= 500) & (df['Preis_Euro'] <= 90000)]
df = df[(df['Kilometerstand'] >= 0) & (df['Kilometerstand'] <= 450000)]
df = df[(df['Leistung_PS'] >= 60) & (df['Leistung_PS'] <= 600)]

print(f"Verbleibende saubere Datensätze für das ML-Training: {len(df)}\n", flush=True)


# =====================================================================
# 3. MACHINE LEARNING: MODELL-VERGLEICH (BASELINE VS. ENSEMBLE)
# =====================================================================
print("Starte Machine Learning Modellvergleich...", flush=True)

y = df['Preis_Euro']
features = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Getriebe', 'Positiv_Score', 'Negativ_Score']
X = pd.get_dummies(df[features], columns=['Marke_Modell', 'Kraftstoff', 'Getriebe'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Dummy (Baseline)": DummyRegressor(strategy="mean"),
    "Lineare Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost (Standard)": xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, n_jobs=-1),
    "XGBoost (Tuned)": xgb.XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=8, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
}

ergebnisse = []
bestes_modell = None

for name, model in models.items():
    print(f" -> Trainiere {name}...", flush=True)
    start_time = time.time()
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    train_preds = model.predict(X_train)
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
    
    if "Standard" in name:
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
# 4. GRAFIKEN GENERIEREN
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


# =====================================================================
# 5. FINALES WEB-MODELL: LOG-TRANSFORMATION + MONOTONIC CONSTRAINTS
# =====================================================================
print("\nTrainiere finales Hauptmodell (Log-Transformation + Monotone Marktlogik)...", flush=True)

alter = 2024 - df['Baujahr']
df['KM_pro_Jahr'] = df['Kilometerstand'] / alter

features_final = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'KM_pro_Jahr', 'Leistung_PS', 'Kraftstoff', 'Getriebe', 'Positiv_Score', 'Negativ_Score']
X_final = pd.get_dummies(df[features_final], columns=['Marke_Modell', 'Kraftstoff', 'Getriebe'])
y_final = df['Preis_Euro']

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_final, y_final, test_size=0.2, random_state=42)
y_train_log = np.log1p(y_train_f)

# Marktlogik erzwingen:
#  1 = Preis steigt (Baujahr, PS, Positiv_Score)
# -1 = Preis fällt (Kilometerstand, KM_pro_Jahr, Negativ_Score)
#  0 = keine feste Richtung
constraints = []
for col in X_final.columns:
    if col in ['Baujahr', 'Leistung_PS', 'Positiv_Score']:
        constraints.append(1)
    elif col in ['Kilometerstand', 'KM_pro_Jahr', 'Negativ_Score']:
        constraints.append(-1)
    else:
        constraints.append(0)

final_model = xgb.XGBRegressor(
    n_estimators=300,
    learning_rate=0.08,
    max_depth=8,
    monotone_constraints=tuple(constraints),
    random_state=42,
    n_jobs=-1
)
final_model.fit(X_train_f, y_train_log)

# Vorhersage zurück in Euro umrechnen & auswerten
preds_final = np.expm1(final_model.predict(X_test_f))
mask_w211_preis = y_test_f <= 10000
mae_gunstig = mean_absolute_error(y_test_f[mask_w211_preis], preds_final[mask_w211_preis])
mape = np.mean(np.abs((y_test_f - preds_final) / y_test_f)) * 100

print(f" -> Finaler MAE über ALLE Autos (bis 90.000 €): {mean_absolute_error(y_test_f, preds_final):.2f} €")
print(f" -> Finaler MAE bei Autos unter 10.000 € (z.B. W211): {mae_gunstig:.2f} €")
print(f" -> Finaler PROZENTUALER Fehler (MAPE): {mape:.2f} %")

# Erst JETZT (nach dem Training mit Monotonic Constraints) speichern!
joblib.dump(final_model, "xgboost_log_model.pkl")
joblib.dump(list(X_final.columns), "model_log_columns.pkl")
print("\nFERTIG! Das verbesserte Modell wurde als 'xgboost_log_model.pkl' für die Webseite gespeichert!", flush=True)