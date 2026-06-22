import joblib
import pandas as pd
import numpy as np

# 1. Model laden
model = joblib.load("model_randomforestregresor.pkl")

# 2. CSV inlezen
df_predict = pd.read_csv("lessen-subgroepen1.csv", sep=";", decimal=",")

# 3. Basis features uit datum
df_predict["date"] = pd.to_datetime(df_predict["date"], format="%Y%m%d")
df_predict["Weekday"] = df_predict["date"].dt.weekday + 1  # Maandag=1, Zondag=7
df_predict["Month"] = df_predict["date"].dt.month
df_predict["Year"] = df_predict["date"].dt.year

# 4. Tijd features uit 'from' en 'until' kolommen
# From tijd
df_predict["FromHour"] = df_predict["from"] // 100
df_predict["FromMinutes"] = df_predict["from"] % 100

# Until tijd
df_predict["UntilHour"] = df_predict["until"] // 100
df_predict["UntilMinutes"] = df_predict["until"] % 100

# 5. Bereken Lesduur (in minuten)
df_predict["Lesduur"] = ((df_predict["UntilHour"] * 60 + df_predict["UntilMinutes"]) - 
                          (df_predict["FromHour"] * 60 + df_predict["FromMinutes"]))

# 6. Bereken area_per_seat (let op: komma's al vervangen door punten door decimal=",")
df_predict["area_per_seat"] = df_predict["area"] / df_predict["capacity"]

# 7. Hernoem kolommen zoals het model verwacht
df_predict = df_predict.rename(columns={
    "floor": "RoomFloor",
    "roomcategory": "Category",
    "capacity": "Capacity",
    "area": "Area",
    "credits": "ClassCredits",
    "subgroup": "SubgroupCode",
    "program": "ProgramName",
    "activity": "CanonicalActivity"
})

# 8. Definieer features (in dezelfde volgorde als tijdens training!)
# Dit is de volgorde zoals je model die verwacht - pas aan als nodig!
features = [
    "Weekday", "Month", "Year",
    "FromHour", "FromMinutes",
    "UntilHour", "UntilMinutes",  # Vergeet deze niet!
    "Lesduur",
    "ClassCredits", "RoomFloor", "Capacity", "Area",
    "area_per_seat",
    "Category", "SubgroupCode", "ProgramName", "CanonicalActivity"
]

# 9. Controleer of alle features bestaan
print("🔍 Controleren of alle features aanwezig zijn...")
missing_features = set(features) - set(df_predict.columns)
if missing_features:
    print(f"❌ MISSING FEATURES: {missing_features}")
    print(f"\nBeschikbare kolommen: {df_predict.columns.tolist()}")
    raise ValueError("Pas de feature lijst aan!")
else:
    print(f"✓ Alle {len(features)} features zijn aanwezig!")

# 10. Check voor eventuele NaN waarden
if df_predict[features].isnull().any().any():
    print("⚠️ Waarschuwing: NaN waarden gevonden in features!")
    print(df_predict[features].isnull().sum())
    # Vul eventueel NaN waarden op
    df_predict[features] = df_predict[features].fillna(0)

# 11. Voorspellingen maken
print("\n📊 Voorspellingen maken...")
df_predict["aanwezigheidsgraad"] = model.predict(df_predict[features])

# 12. Resultaat tonen
print("\n✅ Resultaten:")
print(df_predict[["date", "SubgroupCode", "CanonicalActivity", "aanwezigheidsgraad"]])

# Optioneel: opslaan naar CSV
df_predict[["date", "SubgroupCode", "CanonicalActivity", "aanwezigheidsgraad"]].to_csv("voorspellingen.csv", index=False, sep=";")
print("\n💾 Voorspellingen opgeslagen in 'voorspellingen.csv'")