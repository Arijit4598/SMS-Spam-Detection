import webbrowser
import threading
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Annotated
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import uvicorn
from fastapi.responses import RedirectResponse

# Download NLTK resources
nltk.download('punkt')
nltk.download('punkt_tab')  # Fix for new NLTK versions
nltk.download('stopwords')

# Load model and vectorizer safely
try:
    with open('model12.pkl', 'rb') as f:
        model1 = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
except FileNotFoundError as e:
    raise RuntimeError("Model or vectorizer file not found. Ensure 'model12.pkl' and 'vectorizer.pkl' are in the same directory.") from e

# Preprocessing
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text: str) -> str:
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stop_words and i not in string.punctuation]
    y = [stemmer.stem(i) for i in y]
    return " ".join(y)

# FastAPI app
app = FastAPI(title="SMS Spam Classifier API", version="1.1")

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserInput(BaseModel):
    sms: Annotated[str, Field(..., description="Enter SMS message")]

@app.get("/")
def root():
    return RedirectResponse(url="/sms")

# Serve frontend HTML
@app.get("/sms", response_class=HTMLResponse)
def serve_frontend():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>SMS Spam Classifier</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f7f7f7;
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
            }
            .container {
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
                width: 400px;
            }
            textarea {
                width: 100%;
                height: 100px;
                padding: 10px;
                margin-bottom: 10px;
            }
            button {
                padding: 10px 20px;
                background: #007bff;
                color: white;
                border: none;
                cursor: pointer;
                border-radius: 5px;
            }
            button:hover {
                background: #0056b3;
            }
            .result {
                margin-top: 15px;
                font-weight: bold;
            }
        </style>
    </head>
    <body>

    <div class="container">
        <h2>SMS Spam Classifier</h2>
        <textarea id="smsInput" placeholder="Enter your SMS here..."></textarea>
        <button onclick="predictSMS()">Check</button>
        <div id="result" class="result"></div>
    </div>

    <script>
        async function predictSMS() {
            const sms = document.getElementById("smsInput").value;
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ sms: sms })
            });

            if (response.ok) {
                const data = await response.json();
                document.getElementById("result").innerText = `Prediction: ${data.prediction}`;
            } else {
                document.getElementById("result").innerText = "Error: Unable to get prediction.";
            }
        }
    </script>

    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

# Prediction API
@app.post("/predict")
def predict_sms(data: UserInput):
    transformed_sms = transform_text(data.sms)
    vector_input = vectorizer.transform([transformed_sms])

    result1 = model1.predict(vector_input)[0]

    # Confidence score if available
    confidence = None
    if hasattr(model1, "predict_proba"):
        confidence = round(float(max(model1.predict_proba(vector_input)[0])), 3)

    prediction_label = "spam" if result1 == 1 else "not spam"
    return JSONResponse(
        status_code=200,
        content={"prediction": prediction_label, "confidence": confidence}
    )

# Health check route
@app.get("/ping")
def health_check():
    return {"status": "ok"}

# Function to open frontend automatically
def open_frontend():
    webbrowser.open("http://127.0.0.1:8000/sms")

if __name__ == "__main__":
    threading.Timer(1.5, open_frontend).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
