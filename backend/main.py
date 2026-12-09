import os
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr, Field
from pwdlib import PasswordHash
from jose import jwt, JWTError
from tensorflow.keras.models import load_model

# =========================================================
# 1. CONFIG
# =========================================================
SECRET_KEY = os.getenv("SECRET_KEY", "change-this-secret-before-deployment")
ALGORITHM = "HS256"
TOKEN_EXPIRE_MINUTES = 1440

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models"))
DATABASE = os.path.join(BASE_DIR, "users.db")

app = FastAPI(title="Agriculture AI API")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")
password_hash = PasswordHash.recommended()


# =========================================================
# 2. SIMPLE MODEL LOADING HELPERS
# =========================================================
def load_pkl(folder, filename):
    path = os.path.join(MODELS_DIR, folder, filename)
    if not os.path.exists(path):
        print(f"[NOT FOUND] {path}")
        return None
    print(f"[LOADED] {path}")
    return joblib.load(path)


def load_keras(folder, filename):
    path = os.path.join(MODELS_DIR, folder, filename)
    if not os.path.exists(path):
        print(f"[NOT FOUND] {path}")
        return None
    print(f"[LOADED] {path}")
    return load_model(path)


def load_json(folder, filename):
    path = os.path.join(MODELS_DIR, folder, filename)
    if not os.path.exists(path):
        print(f"[NOT FOUND] {path}")
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# =========================================================
# 3. LOAD YOUR ACTUAL MODELS FROM THE SCREENSHOT
# =========================================================

# Agriculture NLP
nlp_model = load_pkl("AgricultureNlp", "agriculture_nlp_model.pkl")
nlp_classes = load_json("AgricultureNlp", "classes.json")
nlp_questions = None
nlp_csv_path = os.path.join(
    MODELS_DIR, "AgricultureNlp", "labelled_agriculture_questions.csv"
)
nlp_data = pd.read_csv(nlp_csv_path) if os.path.exists(nlp_csv_path) else None

# Crop recommendation
crop_model = load_keras("Crop", "crop_recommendation.keras")
crop_scaler = load_pkl("Crop", "crop_scaler.pkl")
crop_encoder = load_pkl("Crop", "crop_label_encoder.pkl")
crop_metadata = load_pkl("Crop", "crop_metadata.pkl")

# Fertilizer recommendation
fertilizer_model = load_pkl("Fertilizer", "fertilizer_rf.pkl")
fertilizer_encoder = load_pkl("Fertilizer", "fertilizer_label_encoder.pkl")
fertilizer_features = load_pkl("Fertilizer", "fertilizer_features.pkl")

# Pest classification
pest_model = load_keras("Pest", "best_pest_cnn.keras")
pest_classes = load_json("Pest", "pest_classes.json")

# No Disease model/folder is visible in the provided screenshot.
disease_model = None
disease_classes = None


# =========================================================
# 4. SQLITE DATABASE + JWT AUTHENTICATION
# =========================================================
def get_connection():
    return sqlite3.connect(DATABASE)


with get_connection() as connection:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)


class RegisterData(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class CropData(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float


class FertilizerData(BaseModel):
    Nitrogen: float
    Potassium: float
    Phosphorous: float


class ChatData(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


def create_token(email):
    expiry = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_EXPIRE_MINUTES)
    payload = {"sub": email, "exp": expiry}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")
        if not email:
            raise HTTPException(status_code=401, detail="Invalid token")
        return email
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


@app.post("/register")
def register(data: RegisterData):
    try:
        with get_connection() as connection:
            connection.execute(
                "INSERT INTO users (email, password) VALUES (?, ?)",
                (data.email.lower(), password_hash.hash(data.password))
            )
        return {"message": "Registration successful"}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Email already registered")


@app.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    with get_connection() as connection:
        user = connection.execute(
            "SELECT email, password FROM users WHERE email = ?",
            (form.username.lower(),)
        ).fetchone()

    if not user or not password_hash.verify(form.password, user[1]):
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    return {
        "access_token": create_token(user[0]),
        "token_type": "bearer"
    }


@app.get("/profile")
def profile(user: str = Depends(current_user)):
    return {"email": user}


# =========================================================
# 5. CROP RECOMMENDATION
# Features: N, P, K, temperature, humidity, ph, rainfall
# =========================================================
@app.post("/predict/crop")
def predict_crop(data: CropData, user: str = Depends(current_user)):
    if crop_model is None or crop_scaler is None or crop_encoder is None:
        raise HTTPException(
            status_code=500,
            detail="Crop model, scaler, or label encoder is missing. Check models/Crop."
        )

    values = [[
        data.N, data.P, data.K, data.temperature,
        data.humidity, data.ph, data.rainfall
    ]]

    values = crop_scaler.transform(values)
    probabilities = crop_model.predict(np.asarray(values), verbose=0)
    class_id = int(np.argmax(probabilities, axis=1)[0])
    crop_name = crop_encoder.inverse_transform([class_id])[0]

    return {"recommended_crop": str(crop_name)}


# =========================================================
# 6. FERTILIZER RECOMMENDATION
# Features: Nitrogen, Potassium, Phosphorous
# =========================================================
@app.post("/predict/fertilizer")
def predict_fertilizer(data: FertilizerData, user: str = Depends(current_user)):
    if fertilizer_model is None:
        raise HTTPException(
            status_code=500,
            detail="fertilizer_rf.pkl not found in models/Fertilizer."
        )

    values = [[data.Nitrogen, data.Potassium, data.Phosphorous]]
    prediction = fertilizer_model.predict(values)[0]

    # Decode numeric class predictions when the saved encoder supports it.
    if fertilizer_encoder is not None:
        try:
            prediction = fertilizer_encoder.inverse_transform([int(prediction)])[0]
        except (ValueError, TypeError, IndexError):
            pass

    return {"recommended_fertilizer": str(prediction)}


# =========================================================
# 7. PEST IMAGE CLASSIFICATION
# =========================================================
def get_class_names(classes_file):
    if isinstance(classes_file, dict):
        if "classes" in classes_file:
            return classes_file["classes"]
        if "class_names" in classes_file:
            return classes_file["class_names"]
        # If JSON maps class indices to labels, order by numeric index.
        try:
            return [v for k, v in sorted(classes_file.items(), key=lambda item: int(item[0]))]
        except (ValueError, TypeError):
            return list(classes_file.values())
    return classes_file


def predict_image(model, classes_file, image_bytes):
    if model is None or classes_file is None:
        raise HTTPException(status_code=500, detail="Pest model or pest_classes.json is missing.")

    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB").resize((128, 128))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    result = model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0]
    index = int(np.argmax(result))
    class_names = get_class_names(classes_file)

    return {
        "prediction": str(class_names[index]),
        "confidence": float(result[index])
    }


@app.post("/predict/pest")
async def predict_pest(
    file: UploadFile = File(...),
    user: str = Depends(current_user)
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image.")
    return predict_image(pest_model, pest_classes, await file.read())


# =========================================================
# 8. AGRICULTURE NLP
# The screenshot shows one NLP .pkl and a labelled CSV.
# This endpoint works directly if the .pkl is a complete
# TF-IDF + classifier Pipeline. A classifier-only pickle
# needs its fitted TF-IDF vectorizer as another artifact.
# =========================================================
@app.post("/chat")
def agriculture_chat(data: ChatData, user: str = Depends(current_user)):
    if nlp_model is None:
        raise HTTPException(status_code=500, detail="agriculture_nlp_model.pkl not found.")

    try:
        predicted_class = nlp_model.predict([data.question])[0]
        return {"predicted_category": str(predicted_class)}
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                "Could not predict the NLP category. agriculture_nlp_model.pkl may contain "
                "only the classifier; if so, also save and load the fitted TF-IDF vectorizer. "
                f"Model error: {str(exc)}"
            )
        )


# =========================================================
# 9. HOME + MODEL STATUS
# =========================================================
@app.get("/")
def home():
    return {"message": "Agriculture AI API is running", "docs": "/docs"}


@app.get("/models/status")
def models_status(user: str = Depends(current_user)):
    return {
        "agriculture_nlp": nlp_model is not None,
        "crop": crop_model is not None,
        "crop_scaler": crop_scaler is not None,
        "crop_encoder": crop_encoder is not None,
        "fertilizer": fertilizer_model is not None,
        "fertilizer_encoder": fertilizer_encoder is not None,
        "fertilizer_features": fertilizer_features is not None,
        "pest": pest_model is not None,
        "pest_classes": pest_classes is not None,
        "disease": False
    }
