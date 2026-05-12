# Gadget Resale Value Predictor 🤖

AI-powered full-stack web app that predicts the resale value of electronic gadgets using Machine Learning.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Node.js, Express, EJS, Bootstrap 5 |
| Backend | Python, Flask, scikit-learn, XGBoost |
| Database | MongoDB (optional, for history) |
| ML Models | Linear Regression, Decision Tree, Random Forest, XGBoost |

## Project Structure

```
GADGET_RESALE_PREDICT-ML/
├── frontend/
│   ├── server.js          # Express server
│   ├── views/             # EJS templates
│   │   ├── index.ejs      # Prediction form
│   │   ├── result.ejs     # Results + charts
│   │   ├── history.ejs    # Prediction history
│   │   ├── admin.ejs      # Admin dashboard
│   │   └── partials/      # Navbar, footer
│   └── public/            # CSS, JS assets
├── backend/
│   ├── app.py             # Flask API server
│   ├── train.py           # Standalone training script
│   ├── requirements.txt
│   └── models/            # Saved trained models (auto-generated)
├── dataset/
│   ├── generate_dataset.py
│   └── gadget_resale_dataset.csv
├── start.bat              # One-click startup (Windows)
└── README.md
```

## Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- MongoDB (optional)

### 1. Install Python dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 2. Generate dataset & train models
```bash
cd dataset
python generate_dataset.py

cd ../backend
python train.py
```

### 3. Install Node.js dependencies
```bash
cd frontend
npm install
```

### 4. Start the application
**Option A – One click (Windows):**
```
Double-click start.bat
```

**Option B – Manual:**
```bash
# Terminal 1 - Python backend
cd backend
python app.py

# Terminal 2 - Node.js frontend
cd frontend
node server.js
```

### 5. Open browser
```
http://localhost:3000
```

## ML Model Results

| Model | R² Score | MAE | RMSE |
|-------|----------|-----|------|
| Linear Regression | ~53% | ~₹12,000 | ~₹17,400 |
| Decision Tree | ~55% | ~₹10,500 | ~₹17,200 |
| Random Forest | ~78% | ~₹7,300 | ~₹12,100 |
| **XGBoost** | **~84%** | **~₹5,800** | **~₹10,300** |

> XGBoost is automatically selected as the best model.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Predict resale price |
| POST | `/api/train` | Retrain all models |
| GET | `/api/metrics` | Get model metrics |
| GET | `/api/history` | Get prediction history |
| GET | `/api/admin/gadgets` | List gadgets |
| POST | `/api/admin/gadgets` | Add gadget |
| GET | `/api/health` | Health check |

## Features
- ✅ 4 ML models with automatic best-model selection
- ✅ Price depreciation graph (year-by-year)
- ✅ Model accuracy comparison chart
- ✅ Prediction history (MongoDB)
- ✅ Admin dashboard with retrain capability
- ✅ Form validation (client + server)
- ✅ Responsive Bootstrap 5 UI
