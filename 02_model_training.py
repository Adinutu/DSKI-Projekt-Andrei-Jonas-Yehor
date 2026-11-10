import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

print("Lade bereinigte Daten...")
try:
    df = pd.read_csv("cleaned_cars_data.csv")
except FileNotFoundError:
    print("Fehler: cleaned_cars_data.csv nicht gefunden. Führe erst 01_data_prep_and_nlp.py aus!")
    exit()

# 1. Features (X) und Zielvariable Preis (y) definieren
# Kategorische Variablen wie 'Kraftstoff' oder 'Marke_Modell' in Zahlen umwandeln (One-Hot-Encoding)
X = pd.get_dummies(df.drop(['Preis_Euro', 'Beschreibung', 'Baureihe'], axis=1), drop_first=True)
y = df['Preis_Euro']

# 2. Train-Test-Split (80% Training, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Modell trainieren
print("Trainiere Random Forest Modell...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Auswertung
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"\nModell-Genauigkeit: Das Modell liegt im Schnitt {mae:.2f} Euro daneben.")

# 5. Feature Importance anzeigen (Welches Merkmal war am wichtigsten?)
importances = model.feature_importances_
feature_names = X.columns
plt.barh(feature_names, importances)
plt.title("Wichtigste Merkmale für den Autopreis")
plt.xlabel("Wichtigkeit")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Grafik 'feature_importance.png' wurde gespeichert.")
