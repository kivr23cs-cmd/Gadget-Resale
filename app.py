from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_pymongo import PyMongo
import pandas as pd
import numpy as np
import pickle, os, json
from datetime import datetime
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

app = Flask(__name__)
CORS(app)

app.config["MONGO_URI"] = "mongodb://localhost:27017/gadget_resale"
try:
    mongo = PyMongo(app)
    MONGO_AVAILABLE = True
except Exception:
    MONGO_AVAILABLE = False

MODEL_PATH = "models/"
os.makedirs(MODEL_PATH, exist_ok=True)

BRANDS = ['Apple', 'Samsung', 'Dell', 'HP', 'Lenovo', 'OnePlus', 'Xiaomi', 'Asus', 'Acer', 'Sony']
TYPES = ['mobile', 'laptop', 'tablet']
CONDITIONS = ['Excellent', 'Good', 'Fair', 'Poor']
PROCESSORS = ['Intel i3', 'Intel i5', 'Intel i7', 'AMD Ryzen 5', 'AMD Ryzen 7',
              'Snapdragon 888', 'Apple M1', 'MediaTek Helio']

encoders = {}
scaler = StandardScaler()
best_model = None
model_metrics = {}


def load_and_preprocess():
    df = pd.read_csv("../dataset/gadget_resale_dataset.csv")
    cat_cols = ['brand', 'gadget_type', 'condition', 'processor']
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    return df


def train_models():
    global best_model, model_metrics, scaler
    df = load_and_preprocess()
    X = df.drop('resale_price', axis=1)
    y = df['resale_price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)

    results = {}
    trained = {}
    for name, model in models.items():
        use_scaled = name == 'Linear Regression'
        Xtr = X_train_sc if use_scaled else X_train
        Xte = X_test_sc if use_scaled else X_test
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        r2 = r2_score(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        results[name] = {'r2': round(r2, 4), 'mae': round(mae, 2), 'rmse': round(rmse, 2)}
        trained[name] = model

    best_name = max(results, key=lambda k: results[k]['r2'])
    model_metrics['results'] = results
    model_metrics['best'] = best_name

    with open(MODEL_PATH + "best_model.pkl", "wb") as f:
        pickle.dump(trained[best_name], f)
    with open(MODEL_PATH + "encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    with open(MODEL_PATH + "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODEL_PATH + "metrics.json", "w") as f:
        json.dump(model_metrics, f)
    with open(MODEL_PATH + "best_name.txt", "w") as f:
        f.write(best_name)

    best_model = trained[best_name]
    print(f"Training complete. Best model: {best_name} (R²={results[best_name]['r2']})")
    return results, best_name


def load_saved_models():
    global best_model, model_metrics, scaler, encoders
    try:
        with open(MODEL_PATH + "best_model.pkl", "rb") as f:
            best_model = pickle.load(f)
        with open(MODEL_PATH + "encoders.pkl", "rb") as f:
            encoders.update(pickle.load(f))
        with open(MODEL_PATH + "scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open(MODEL_PATH + "metrics.json", "r") as f:
            model_metrics.update(json.load(f))
        return True
    except Exception:
        return False


def encode_input(data):
    row = {
        'brand': encoders['brand'].transform([data['brand']])[0],
        'gadget_type': encoders['gadget_type'].transform([data['gadget_type']])[0],
        'age_years': float(data['age_years']),
        'usage_months': float(data['usage_months']),
        'condition': encoders['condition'].transform([data['condition']])[0],
        'ram_gb': int(data['ram_gb']),
        'storage_gb': int(data['storage_gb']),
        'processor': encoders['processor'].transform([data['processor']])[0],
        'battery_health': int(data['battery_health']),
        'original_price': float(data['original_price']),
    }
    return pd.DataFrame([row])


@app.route('/api/train', methods=['POST'])
def train():
    results, best = train_models()
    return jsonify({'status': 'success', 'metrics': results, 'best_model': best})


@app.route('/api/predict', methods=['POST'])
def predict():
    if best_model is None:
        if not load_saved_models():
            train_models()
    data = request.json
    try:
        X = encode_input(data)
        best_name = open(MODEL_PATH + "best_name.txt").read().strip()
        if best_name == 'Linear Regression':
            X_input = scaler.transform(X)
        else:
            X_input = X
        prediction = float(best_model.predict(X_input)[0])
        prediction = max(500, round(prediction, 2))

        depreciation = []
        for yr in range(0, 7):
            temp = data.copy()
            temp['age_years'] = yr
            temp['battery_health'] = max(20, int(data['battery_health']) - yr * 8)
            Xi = encode_input(temp)
            Xi_input = scaler.transform(Xi) if best_name == 'Linear Regression' else Xi
            val = max(500, float(best_model.predict(Xi_input)[0]))
            depreciation.append({'year': yr, 'price': round(val, 2)})

        result = {
            'predicted_price': prediction,
            'best_model': best_name,
            'accuracy': model_metrics.get('results', {}).get(best_name, {}).get('r2', 0),
            'mae': model_metrics.get('results', {}).get(best_name, {}).get('mae', 0),
            'depreciation': depreciation,
            'all_metrics': model_metrics.get('results', {})
        }

        if MONGO_AVAILABLE:
            try:
                record = {**data, 'predicted_price': prediction, 'timestamp': datetime.utcnow()}
                mongo.db.predictions.insert_one(record)
            except Exception:
                pass

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    if not model_metrics:
        load_saved_models()
    return jsonify(model_metrics)


@app.route('/api/history', methods=['GET'])
def get_history():
    if not MONGO_AVAILABLE:
        return jsonify([])
    try:
        records = list(mongo.db.predictions.find({}, {'_id': 0}).sort('timestamp', -1).limit(50))
        for r in records:
            if 'timestamp' in r:
                r['timestamp'] = r['timestamp'].isoformat()
        return jsonify(records)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/admin/gadgets', methods=['GET'])
def get_gadgets():
    if not MONGO_AVAILABLE:
        return jsonify([])
    try:
        gadgets = list(mongo.db.gadgets.find({}, {'_id': 0}).limit(100))
        return jsonify(gadgets)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/admin/gadgets', methods=['POST'])
def add_gadget():
    if not MONGO_AVAILABLE:
        return jsonify({'error': 'MongoDB not available'}), 503
    try:
        data = request.json
        data['created_at'] = datetime.utcnow()
        mongo.db.gadgets.insert_one(data)
        return jsonify({'status': 'added'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'xgboost': XGBOOST_AVAILABLE, 'mongo': MONGO_AVAILABLE})


if __name__ == '__main__':
    if not load_saved_models():
        print("No saved models found. Training now...")
        train_models()
    app.run(port=5000, debug=True)
