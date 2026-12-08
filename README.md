# 🚢 Titanic Survival Prediction System

A full-stack machine learning application that estimates passenger survival odds on the RMS Titanic. Built with a unified **Scikit-Learn pipeline**, served via a **FastAPI** REST API, and wrapped in an interactive **Streamlit** web interface.

### 🌐 Live Deployments
- **Interactive Web App:** [titanic-data-prediction.streamlit.app](https://titanic-data-prediction.streamlit.app/)
- **Prediction API:** [titanic-data-prediction.vercel.app](https://titanic-data-prediction.vercel.app) *(Swagger UI available at `/docs`)*

---

## 🏗️ System Architecture

```text
┌─────────────────────┐      JSON Payload       ┌──────────────────────┐
│  Streamlit Frontend │ ──────────────────────► │   FastAPI Backend    │
│  (frontend/app.py)  │ ◄────────────────────── │  (backend/main.py)   │
└─────────────────────┘   Prediction Response   └──────────┬───────────┘
                                                           │
                                                           ▼
                                                ┌──────────────────────┐
                                                │ Scikit-Learn Pipeline│
                                                │ (titanic_pipeline.pkl│
                                                └──────────────────────┘
```

### Core Capabilities
- **Zero-Leakage Preprocessing:** Bundles imputation, scaling, encoding, and classification into a single serialized `.pkl` artifact so inference matches training exactly.
- **Validated REST Endpoints:** FastAPI enforces strict range and type checks on incoming passenger data and auto-generates interactive documentation.
- **Decoupled Cloud Hosting:** Backend API runs serverless on Vercel while the user interface runs independently on Streamlit Community Cloud.

---

## 🧠 Model & Pipeline Breakdown

Trained on the [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic) (891 passenger records) inside `titanic_survival_pred.ipynb`.

### Preprocessing & Classifier

| Feature Group | Columns | Transformation Steps |
| :--- | :--- | :--- |
| **Numerical** | `Age`, `SibSp`, `Parch`, `Fare` | `SimpleImputer(median)` → `StandardScaler()` |
| **Categorical** | `Pclass`, `Sex`, `Embarked` | `SimpleImputer(most_frequent)` → `OneHotEncoder()` |
| **Dropped** | `PassengerId`, `Name`, `Ticket`, `Cabin` | Excluded prior to training |
| **Estimator** | — | **Logistic Regression** |

### Performance Metrics
Evaluated using a stratified 80/20 train-test split alongside 5-fold cross-validation on the training set:

- **Test Accuracy:** `83.24%`
- **5-Fold CV Mean Accuracy:** `78.65%` *(conservative baseline estimate)*
- **Recall (Survivors):** `75%`
- **Recall (Non-Survivors):** `88%`

---

## 📂 Repository Layout

```text
├── backend/
│   ├── models/
│   │   └── titanic_pipeline.pkl   # Serialized preprocessing + Logistic Regression model
│   ├── main.py                    # FastAPI app & Pydantic validation schemas
│   └── requirements.txt           # Backend dependencies (pinned scikit-learn version)
├── frontend/
│   ├── app.py                     # Streamlit UI form & API client
│   ├── requirements.txt           # Frontend dependencies
│   └── .env.example               # Template for local environment variables
├── sample_data/
│   └── titanic_dataset.csv        # Raw training dataset (891 rows)
├── titanic_survival_pred.ipynb    # EDA, pipeline construction, and evaluation
└── README.md
```

---

## 💻 Local Setup Guide

**Prerequisites:** Python 3.12

### Step 1: Launch the FastAPI Backend
Run the server from inside the `backend` directory so relative paths resolve properly:

```bash
cd backend
python -m venv .venv

# Activate virtual environment:
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload
```
> The API will listen at `http://127.0.0.1:8000` (Docs at `http://127.0.0.1:8000/docs`).

### Step 2: Launch the Streamlit Frontend
Open a second terminal from the repository root:

```bash
cd frontend
python -m venv .venv

# Activate virtual environment:
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file inside `frontend/` pointing to your local API:
```env
API_URL=http://127.0.0.1:8000
```

Start the web interface:
```bash
streamlit run app.py
```

---

## 🔌 API Documentation

### Health Check
- **`GET /`** → Verifies service status. Returns `{"message": "Titanic Survival Prediction API is running!"}`.

### Generate Prediction
- **`POST /predict`** → Accepts passenger attributes and returns a binary survival classification.

#### Request Schema

| Parameter | Type | Required | Constraints / Notes |
| :--- | :--- | :--- | :--- |
| `Pclass` | `int` | Yes | Ticket class: `1`, `2`, or `3` |
| `Sex` | `str` | Yes | `"male"` or `"female"` |
| `Age` | `float` | No | `0` to `100` (auto-imputed if null) |
| `SibSp` | `int` | Yes | `>= 0` (siblings/spouses aboard) |
| `Parch` | `int` | Yes | `>= 0` (parents/children aboard) |
| `Fare` | `float` | Yes | `>= 0` (ticket fare) |
| `Embarked` | `str` | No | `"S"`, `"C"`, or `"Q"` (auto-imputed if null) |
| `Cabin` | `str` | No | Accepted by schema, ignored by model |

#### Sample Request (`cURL`)
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 3,
    "Sex": "male",
    "Age": 22,
    "SibSp": 1,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
  }'
```

#### Sample Response (`200 OK`)
```json
{
  "prediction": 0,
  "result": "Did not survive"
}
```
*(Returns `HTTP 422 Unprocessable Entity` if numeric fields violate range rules.)*

---

## 🚀 Cloud Deployment Notes

1. **Vercel (Backend):** Import the repo, set the **Root Directory** to `backend`, select **Python 3.12**, and deploy.
2. **Streamlit Community Cloud (Frontend):** Point the app entrypoint to `frontend/app.py` (Python 3.12) and add your deployed Vercel URL under **App Settings → Secrets**:
   ```toml
   API_URL = "https://titanic-data-prediction.vercel.app"
   ```
   *(Note: Serverless cold starts on Vercel may cause a brief delay on the very first prediction request.)*
3. **Version Pinning:** Keep the `scikit-learn` version in `backend/requirements.txt` strictly aligned with the environment used to export `titanic_pipeline.pkl`.

---

## ⚠️ Scope & Future Roadmap

**Current Constraints**
- Built for educational purposes on a small 891-row historical dataset.
- Outputs hard binary labels (`0`/`1`) rather than calibrated confidence probabilities.
- Public endpoints do not implement rate limiting or API key authentication.

**Planned Improvements**
- [ ] Expose survival confidence percentages via `predict_proba()`.
- [ ] Engineer high-signal features (`Title` extraction from `Name`, `FamilySize`, `IsAlone`, and `HasCabin`).
- [ ] Benchmark ensemble models (`RandomForestClassifier`, `XGBoost`) against the Logistic Regression baseline.
