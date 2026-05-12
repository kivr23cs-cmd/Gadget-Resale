import pandas as pd
import numpy as np
import pickle, os, json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

MODEL_PATH = "models/"
os.makedirs(MODEL_PATH, exist_ok=True)

df = pd.read_csv("../dataset/gadget_resale_dataset.csv")
cat_cols = ['brand', 'gadget_type', 'condition', 'processor']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('resale_price', axis=1)
y = df['resale_price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = {
    'Linear Regression': (LinearRegression(), True),
    'Decision Tree': (DecisionTreeRegressor(max_depth=10, random_state=42), False),
    'Random Forest': (RandomForestRegressor(n_estimators=100, random_state=42), False),
}
if XGBOOST_AVAILABLE:
    models['XGBoost'] = (XGBRegressor(n_estimators=100, random_state=42, verbosity=0), False)

results = {}
trained = {}
for name, (model, use_scaled) in models.items():
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc if use_scaled else X_test
    model.fit(Xtr, y_train)
    preds = model.predict(Xte)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {'r2': round(r2, 4), 'mae': round(mae, 2), 'rmse': round(rmse, 2)}
    trained[name] = model
    print(f"{name}: R²={round(r2,4)}, MAE={round(mae,2)}, RMSE={round(rmse,2)}")

best_name = max(results, key=lambda k: results[k]['r2'])
print(f"\nBest Model: {best_name}")

with open(MODEL_PATH + "best_model.pkl", "wb") as f:
    pickle.dump(trained[best_name], f)
with open(MODEL_PATH + "encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)
with open(MODEL_PATH + "scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open(MODEL_PATH + "metrics.json", "w") as f:
    json.dump({'results': results, 'best': best_name}, f)
with open(MODEL_PATH + "best_name.txt", "w") as f:
    f.write(best_name)

print("Models saved to models/")
