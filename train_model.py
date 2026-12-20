"""
train_model.py
Trains a RandomForest Regressor on car_data.csv and saves model + encoders.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load
df = pd.read_csv("car_data.csv")
print(f"Loaded {len(df)} rows")

# Drop Age (redundant with Year)
df = df.drop(columns=["Age"])

X = df.drop(columns=["Price"])
y = df["Price"]

categorical = ["Brand", "Fuel_Type", "Transmission", "Body_Type"]
numerical = ["Year", "Engine_Size", "Horsepower", "Mileage", "Owners"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ("num", StandardScaler(), numerical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                   max_depth=4, random_state=42),
}

best_model, best_score, best_name = None, -1e9, ""

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"\n{name}:")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  R²   : {r2:.4f}")

    if r2 > best_score:
        best_score = r2
        best_model = pipe
        best_name = name

print(f"\n🏆 Best model: {best_name} (R² = {best_score:.4f})")

joblib.dump(best_model, "car_model.pkl")

# Save metadata
meta = {
    "categorical": categorical,
    "numerical": numerical,
    "brands": sorted(df["Brand"].unique().tolist()),
    "fuel_types": sorted(df["Fuel_Type"].unique().tolist()),
    "transmissions": sorted(df["Transmission"].unique().tolist()),
    "body_types": sorted(df["Body_Type"].unique().tolist()),
    "r2_score": best_score,
}
joblib.dump(meta, "model_meta.pkl")
print("💾 Saved car_model.pkl and model_meta.pkl")