import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb

print("Starte Datenvorbereitung...")

# 1. Daten laden 
df = pd.read_csv("data.csv")

# 2. Spalten anpassen
df = df.rename(columns={
    'offer_description': 'Beschreibung',
    'price_in_euro': 'Preis_Euro',
    'year': 'Baujahr',
    'mileage_in_km': 'Kilometerstand',
    'power_ps': 'Leistung_PS',
    'fuel_type': 'Kraftstoff'
})

# Wir fügen die getrennten Spalten 'brand' und 'model' zu einer einzigen zusammen
df['Marke_Modell'] = df['brand'] + ' ' + df['model']


# --- 2.5 FILTERN AUF EURE 5 AUTOS ---
print(f"Anzahl Autos vor dem Filtern: {len(df)}")

# Wir nutzen direkt eure kombinierte Spalte und wandeln sie in Kleinbuchstaben um
mm = df['Marke_Modell'].astype(str).str.lower()

# 1. VW Passat & Golf
cond_vw = mm.str.contains('volkswagen|vw', regex=True) & mm.str.contains('golf|passat', regex=True)

# 2. Audi A4 (Das \b sorgt dafür, dass nur das exakte Wort 'a4' gefunden wird, nicht z.B. 'a40')
cond_audi = mm.str.contains('audi', regex=True) & mm.str.contains(r'\ba4\b', regex=True)

# 3. BMW 5er (Sucht nach 5er, 5 series oder 500er Zahlen wie 520, 530 durch \b5[0-9]{2})
cond_bmw = mm.str.contains('bmw', regex=True) & mm.str.contains(r'5er|5 series|\b5[0-9]{2}', regex=True)

# 4. Mercedes E-Klasse
# \be\s?-?[0-9]{2,3}\b findet punktgenau "e 220", "e220", "e-220", "e 63" oder "e350"
cond_mb = mm.str.contains('mercedes', regex=True) & mm.str.contains(r'e-klasse|e klasse|e-class|\be\s?-?[0-9]{2,3}\b|w211|w212', regex=True)

# Wende den Filter an
df = df[cond_vw | cond_audi | cond_bmw | cond_mb]

print(f"Anzahl Autos nach dem Filtern (jetzt mit ALLEN 5 Modellen): {len(df)}")


# --- 3. NLP Light: Positiv / Negativ Wörter im Text finden ---
positiv_words = ['scheckheft', 'tüv neu', '1. hand', 'garagenwagen', 'unfallfrei', 'vollausstattung']
negativ_words = ['bastler', 'export', 'rost', 'ruckelt', 'schaden', 'motorkontrollleuchte']

print("Durchsuche die Texte nach Schlüsselwörtern...")

# Zählt, wie oft gute/schlechte Wörter vorkommen
df['Positiv_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in positiv_words if w in str(x)))
df['Negativ_Score'] = df['Beschreibung'].str.lower().apply(lambda x: sum(1 for w in negativ_words if w in str(x)))

# Bereinigte Daten als Backup speichern
df.to_csv("cleaned_cars_data.csv", index=False)
print("Daten bereinigt und als Backup gespeichert!\n")


# =====================================================================
# 4. MACHINE LEARNING (XGBOOST) - Das Modell lernt die Preise
# =====================================================================
# =====================================================================
# 4. MACHINE LEARNING (XGBOOST) - Das Modell lernt die Preise
# =====================================================================
print("Starte Machine Learning Phase...")

# 1. Die sauberen Daten laden
df = pd.read_csv("cleaned_cars_data.csv")

# --- NEU: Zwinge wichtige Spalten in ein reines Zahlenformat ---
# 'errors=coerce' wandelt kaputte Einträge (z.B. "150 PS" statt "150") in leere Zellen (NaN) um
df['Baujahr'] = pd.to_numeric(df['Baujahr'], errors='coerce')
df['Leistung_PS'] = pd.to_numeric(df['Leistung_PS'], errors='coerce')
df['Kilometerstand'] = pd.to_numeric(df['Kilometerstand'], errors='coerce')
df['Preis_Euro'] = pd.to_numeric(df['Preis_Euro'], errors='coerce')
# ---------------------------------------------------------------

# Alle Zeilen löschen, bei denen der Preis oder andere wichtige Daten fehlen
df = df.dropna(subset=['Preis_Euro', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff'])

# y ist das, was wir vorhersagen wollen (der Preis):
y = df['Preis_Euro']

# X sind unsere Anhaltspunkte (unsere Merkmale):
features = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Positiv_Score', 'Negativ_Score']
X = df[features]

# Text in Zahlen umwandeln (One-Hot-Encoding für Marke und Kraftstoff)
X = pd.get_dummies(X, columns=['Marke_Modell', 'Kraftstoff'])

# Train-Test-Split (80 % der Autos zum Lernen, 20 % zum Überprüfen)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Trainiere das XGBoost-Modell (das kann ein paar Sekunden dauern)...")

# Das Modell trainieren
model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# Das Modell auf die Probe stellen
vorhersagen = model.predict(X_test)

# Fehler berechnen
fehler = mean_absolute_error(y_test, vorhersagen)
genauigkeit = r2_score(y_test, vorhersagen)

print(f"\n--- ERGEBNISSE ---")
print(f"Durchschnittlicher Fehler (MAE): {fehler:.2f} Euro")
print(f"Genauigkeit des Modells (R2-Score): {genauigkeit*100:.2f} %")
print("Starte Machine Learning Phase...")

# Alle Zeilen löschen, bei denen der Preis oder andere wichtige Daten fehlen (NaNs verhindern Abstürze)
df = df.dropna(subset=['Preis_Euro', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff'])

# y ist das, was wir vorhersagen wollen (der Preis):
y = df['Preis_Euro']

# X sind unsere Anhaltspunkte (unsere Merkmale):
features = ['Marke_Modell', 'Baujahr', 'Kilometerstand', 'Leistung_PS', 'Kraftstoff', 'Positiv_Score', 'Negativ_Score']
X = df[features]

# Text in Zahlen umwandeln (One-Hot-Encoding für Marke und Kraftstoff)
X = pd.get_dummies(X, columns=['Marke_Modell', 'Kraftstoff'])

# Train-Test-Split (80 % der Autos zum Lernen, 20 % zum Überprüfen)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Trainiere das XGBoost-Modell (das kann ein paar Sekunden dauern)...")

# Das Modell trainieren
model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# Das Modell auf die Probe stellen
vorhersagen = model.predict(X_test)

# Fehler berechnen
fehler = mean_absolute_error(y_test, vorhersagen)
genauigkeit = r2_score(y_test, vorhersagen)

print(f"\n--- ERGEBNISSE ---")
print(f"Durchschnittlicher Fehler (MAE): {fehler:.2f} Euro")
print(f"Genauigkeit des Modells (R2-Score): {genauigkeit*100:.2f} %")