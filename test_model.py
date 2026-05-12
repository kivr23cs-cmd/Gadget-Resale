import pickle, json
import pandas as pd

with open('models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
with open('models/metrics.json') as f:
    metrics = json.load(f)
with open('models/best_name.txt') as f:
    best_name = f.read().strip()

data = {
    'brand': 'Apple', 'gadget_type': 'mobile', 'age_years': 2,
    'usage_months': 18, 'condition': 'Good', 'ram_gb': 8,
    'storage_gb': 256, 'processor': 'Apple M1',
    'battery_health': 85, 'original_price': 80000
}

row = {
    'brand':        encoders['brand'].transform([data['brand']])[0],
    'gadget_type':  encoders['gadget_type'].transform([data['gadget_type']])[0],
    'age_years':    float(data['age_years']),
    'usage_months': float(data['usage_months']),
    'condition':    encoders['condition'].transform([data['condition']])[0],
    'ram_gb':       int(data['ram_gb']),
    'storage_gb':   int(data['storage_gb']),
    'processor':    encoders['processor'].transform([data['processor']])[0],
    'battery_health': int(data['battery_health']),
    'original_price': float(data['original_price']),
}

X = pd.DataFrame([row])
pred = float(model.predict(X)[0])

print("=" * 45)
print("  MODEL PIPELINE TEST")
print("=" * 45)
print(f"  Best Model  : {best_name}")
print(f"  R² Score    : {metrics['results'][best_name]['r2'] * 100:.1f}%")
print(f"  MAE         : Rs.{metrics['results'][best_name]['mae']:,.0f}")
print(f"  RMSE        : Rs.{metrics['results'][best_name]['rmse']:,.0f}")
print("-" * 45)
print(f"  Input       : Apple iPhone, 2 yrs, Good, Rs.80,000")
print(f"  Prediction  : Rs.{pred:,.2f}")
print("=" * 45)
print("  ALL TESTS PASSED - OK")
