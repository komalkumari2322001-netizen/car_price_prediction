"""
generate_data.py
Generates a synthetic car dataset and saves it as car_data.csv
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

brands = ["Toyota", "Honda", "Ford", "BMW", "Mercedes", "Audi", "Tesla", "Hyundai", "Kia", "Nissan"]
brand_base = {
    "Toyota": 25000, "Honda": 24000, "Ford": 23000, "BMW": 45000,
    "Mercedes": 48000, "Audi": 43000, "Tesla": 55000, "Hyundai": 20000,
    "Kia": 19000, "Nissan": 22000
}

fuel_types = ["Petrol", "Diesel", "Electric", "Hybrid", "CNG"]
transmissions = ["Manual", "Automatic"]
body_types = ["Sedan", "SUV", "Hatchback", "Coupe", "Pickup"]

data = []

for _ in range(N):
    brand = np.random.choice(brands)
    base = brand_base[brand]

    year = np.random.randint(2005, 2025)
    age = 2025 - year

    fuel = np.random.choice(fuel_types, p=[0.40, 0.25, 0.10, 0.15, 0.10])
    transmission = np.random.choice(transmissions, p=[0.45, 0.55])
    body = np.random.choice(body_types, p=[0.30, 0.30, 0.15, 0.10, 0.15])

    engine_size = round(np.random.uniform(1.0, 4.0), 1)
    mileage = int(np.random.randint(5000, 200000))
    owners = np.random.randint(1, 4)
    horsepower = int(engine_size * np.random.uniform(50, 80))

    # Price logic
    price = base
    price *= (1 - 0.07) ** age                          # depreciation
    price -= mileage * 0.02                              # mileage penalty
    price *= 1.15 if transmission == "Automatic" else 0.90
    price *= {"Sedan": 1.0, "SUV": 1.25, "Hatchback": 0.85,
              "Coupe": 1.20, "Pickup": 1.10}[body]
    price *= {"Petrol": 1.0, "Diesel": 1.05, "Electric": 1.35,
              "Hybrid": 1.20, "CNG": 0.90}[fuel]
    price *= 1 + (engine_size - 2.0) * 0.05
    price *= 1 - (owners - 1) * 0.04
    price += horsepower * 10

    # Noise
    price *= np.random.uniform(0.90, 1.10)
    price = max(1500, price)

    data.append({
        "Brand": brand,
        "Year": year,
        "Age": age,
        "Fuel_Type": fuel,
        "Transmission": transmission,
        "Body_Type": body,
        "Engine_Size": engine_size,
        "Horsepower": horsepower,
        "Mileage": mileage,
        "Owners": owners,
        "Price": round(price, 2)
    })

df = pd.DataFrame(data)
df.to_csv("car_data.csv", index=False)
print(f"✅ Generated {len(df)} records -> car_data.csv")
print(df.head())
print(df.describe())