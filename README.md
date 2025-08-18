# 📩 SMS Spam Detection (FastAPI)

A machine learning project that classifies SMS messages as **Spam** or **Ham** (legitimate).  
This implementation uses **FastAPI** to serve the trained ML model via REST APIs.

---

## 🚀 Features
- Preprocessing of SMS text (stopwords removal, stemming, tokenization)
- Feature extraction using **TF-IDF**
- Multiple machine learning models tested (Naive Bayes, Logistic Regression, SVM, etc.)
- Trained model served using **FastAPI**
- API endpoints for message classification
- Can be easily containerized with Docker for deployment

---

## 🛠️ Tech Stack
- **Python 3**
- **FastAPI**
- **Uvicorn** (ASGI server)
- **Scikit-learn**
- **NLTK** (for text preprocessing)
- **Pandas, NumPy**

---

## 📂 Project Structure

- SMS-Spam-Detection/
- ├── data/ # Dataset (spam.csv or similar)
- ├── notebooks/ # Jupyter notebooks for experiments
- ├── app/
- │ ├── main.py # FastAPI app entrypoint
- │ ├── model.pkl # Trained ML model
- │ ├── vectorizer.pkl # TF-IDF vectorizer
- ├── requirements.txt # Dependencies
- └── README.md # Documentation
