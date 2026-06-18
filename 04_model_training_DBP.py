# ================================
# Model Training (DBP Prediction)
# BP Lifestyle Impact Project
# ================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# -------------------------------
# Step 1: Load processed dataset
# -------------------------------

df = pd.read_csv("data/processed_bp_lifestyle.csv")

features = [
    'Age',
    'BMI',
    'Waist',
    'DietCategory',
    'ActivityLevel',
    'SleepQuality'
]

X = df[features]
y = df['DBP']   # Target = DBP

# -------------------------------
# Step 2: Train-test split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Step 3: Define models (with scaling)
# -------------------------------

models = {
    "Linear Regression": Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        random_state=42
    ),

    "KNN": Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsRegressor(n_neighbors=7))
    ])
}

# -------------------------------
# Step 4: Train & evaluate models
# -------------------------------

print("\nMODEL PERFORMANCE (DBP Prediction)\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"{name}")
    print(f"  MAE  : {mae:.2f}")
    print(f"  RMSE : {rmse:.2f}")
    print(f"  R²   : {r2:.3f}\n")
