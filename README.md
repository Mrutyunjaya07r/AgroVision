# 🌱 AgroVision – AI-Powered Agriculture Recommendation System

**AgroVision** is an AI-powered agriculture application designed to support farmers through intelligent crop recommendations, fertilizer suggestions, pest identification, and plant disease detection.

The project combines Machine Learning, Deep Learning, Natural Language Processing (NLP), and a FastAPI backend to provide data-driven agricultural assistance.

The models are trained separately and saved as reusable artifacts, which are then loaded into the backend for prediction without retraining during API execution.

---

## 🚀 Key Features

### 1. Fertilizer Recommendation – Machine Learning
- Recommends suitable fertilizers based on agricultural input features.
- Uses classification algorithms such as Random Forest and XGBoost.
- Uses preprocessing and label encoding for model training.
- Saves trained models and preprocessing artifacts for backend inference.

### 2. Crop Recommendation – Deep Learning
- Predicts suitable crops based on soil and environmental parameters.
- Uses an Artificial Neural Network (ANN) classification model.
- Processes structured agricultural data to generate crop predictions.

### 3. Pest Classification – Deep Learning
- Identifies agricultural pests from uploaded images.
- Uses a Convolutional Neural Network (CNN).
- Performs image preprocessing before classification.


### 4. Agricultural NLP Classification
- Uses Natural Language Processing to classify agricultural text.
- Implements TF-IDF for text feature extraction.
- Uses Multinomial Naive Bayes for text classification.
- Provides a lightweight alternative to large language models.

---

## 🧠 System Architecture

```text
                  AgroVision
                      |
          +-----------+-----------+
          |                       |
     ML / DL Models           NLP Pipeline
          |                       |
    +-----+------+          TF-IDF Vectorizer
    |     |      |                 |
Fertilizer Crop  Image       Multinomial NB
    ML     ANN   Models             |
                 |                  |
             +---+---+        Text Classification
             |       |
           Pest   Disease
            CNN     CNN
             |
       Saved Model Artifacts
             |
       .pkl / .keras
             |
             v
        FastAPI Backend
             |
      User Authentication
             |
       API Endpoints
             |
       Prediction Results
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, Random Forest, XGBoost |
| Deep Learning | TensorFlow, Keras, ANN, CNN |
| Natural Language Processing | TF-IDF, Multinomial Naive Bayes |
| Backend Framework | FastAPI |
| Data Processing | NumPy, Pandas |
| Image Processing | Pillow, OpenCV |
| Model Serialization | Joblib, Keras |
| Authentication | JWT, Password Hashing |
| Development | Kaggle Notebooks, VS Code |

---

## 📂 Project Structure

```text
AgroVision/
│
├── ML&DLalgo/
│   ├── Fertilizer Recommendation
│   ├── Crop Recommendation
│   ├── Pest Classification
│   └── NLP Classification
│
├── backend/
│   ├── main.py
│   └── ...
│
├── dataset/
│   └── Agricultural Datasets
│
├── models/
│   ├── Trained ML Models (.pkl)
│   ├── ANN Models (.keras)
│   ├── CNN Models (.keras)
│   └── Preprocessing Artifacts
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The structure above describes the main project components. Adjust individual filenames to match the actual files in each directory.*

---

## ⚙️ Model Development Workflow

The project follows a separate training and deployment workflow.

1. **Dataset Preparation:** Agricultural datasets are collected and prepared for each module.
2. **Data Preprocessing:** Missing values, categorical variables, numerical features, and image data are processed as required.
3. **Model Training:** ML and DL models are trained using suitable algorithms.
4. **Model Evaluation:** Models are evaluated using classification metrics such as accuracy, precision, recall, and F1-score.
5. **Model Serialization:** Trained models and preprocessing objects are saved as `.pkl` and `.keras` files.
6. **Backend Integration:** FastAPI loads the saved artifacts and exposes prediction endpoints.
7. **Prediction:** Users provide agricultural inputs or upload images to receive predictions.

---

## 🔐 Backend and Authentication

The backend is developed using **FastAPI**.

Key backend responsibilities include:

- User registration and login.
- Secure password hashing.
- JWT-based authentication.
- Protected API endpoints.
- Loading trained ML and DL models.
- Processing numerical and image-based inputs.
- Returning prediction results through REST APIs.

The models are loaded from the `models/` directory when the backend starts, avoiding unnecessary model training during API requests.

---

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Mrutyunjaya07r/AgroVision.git
cd AgroVision
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and configure the required environment variables.

For example:

```env
SECRET_KEY=your_secure_secret_key
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=1440
```

Use your actual configuration variable names in the backend. Do not commit real secrets or API keys to GitHub.

### 5. Run the FastAPI Backend

From the project root, if the application entry point is `backend/main.py`:

```bash
uvicorn backend.main:app --reload
```

### 6. Access API Documentation

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

You can explore and test the available API endpoints using Swagger UI.

---

## 📊 Model Artifacts

AgroVision uses saved model artifacts to separate model development from backend deployment.

| Module | Model / Technique | Artifact |
|---|---|---|
| Fertilizer Recommendation | Random Forest / XGBoost | `.pkl` |
| Crop Recommendation | Artificial Neural Network | `.keras` |
| Pest Classification | Convolutional Neural Network | `.keras` |
| Plant Disease Classification | Convolutional Neural Network | `.keras` |
| NLP Classification | TF-IDF + Multinomial Naive Bayes | `.pkl` |

---

## 🎯 Project Objectives

- Apply Machine Learning and Deep Learning to real-world agricultural problems.
- Help farmers make informed crop and fertilizer decisions.
- Identify agricultural pests and plant diseases using image classification.
- Apply NLP techniques to agricultural text classification.
- Build a reusable AI backend using FastAPI.
- Integrate authentication and model inference into one application.

---

## 🔮 Future Enhancements

- Multilingual agricultural assistance.
- Weather-based crop recommendations.
- Soil health analysis.
- Agricultural chatbot with retrieval-based question answering.
- Prediction history and personalized farmer dashboards.
- Integration with real-time agricultural data sources.

---

## 👨‍💻 Author

**Mrutyunjaya**

GitHub: [@Mrutyunjaya07r](https://github.com/Mrutyunjaya07r)

**Project:** [AgroVision](https://github.com/Mrutyunjaya07r/AgroVision)

---

⭐ If you find this project useful, consider giving the repository a star!
