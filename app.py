import os
import re
import json
import string
import threading
import webbrowser
import pickle
from pathlib import Path

from groq import AsyncGroq
import nltk
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from pydantic import BaseModel, Field
from typing import Annotated

# Load .env from next to this file, not the current working directory —
# otherwise running `python app.py` from a different folder silently misses it.
load_dotenv(Path(__file__).resolve().parent / ".env")

# --------------------------------------------------
# NLTK resources (quiet + only if missing, so restarts are fast)
# --------------------------------------------------
for resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(
            f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}"
        )
    except LookupError:
        nltk.download(resource, quiet=True)

# --------------------------------------------------
# Load model + vectorizer
# --------------------------------------------------
try:
    with open("model12.pkl", "rb") as f:
        model1 = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
except FileNotFoundError as e:
    raise RuntimeError(
        "Model or vectorizer file not found. Ensure 'model12.pkl' and "
        "'vectorizer.pkl' are in the same directory as app.py."
    ) from e

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

# --------------------------------------------------
# Groq AI cross-check (optional second opinion, free tier)
# --------------------------------------------------
# Free-tier Groq model only. Override via GROQ_MODEL if you want a different
# free Groq model.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

if not GROQ_API_KEY:
    print(
        "[startup warning] GROQ_API_KEY is not set — spam detection will "
        "fall back to the local model only. Add it to a .env file next to "
        "app.py and restart the server."
    )

groq_client = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

LLM_SYSTEM_PROMPT = (
    "You are an SMS spam detector. Given a text message, decide if it is "
    "spam or not. Respond with ONLY a compact JSON object, no markdown, no "
    "extra text, in exactly this shape: "
    '{"prediction": "spam" or "not spam", "confidence": integer 0-100, '
    '"reason": a short reason under 15 words}.'
)


def _extract_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in code fences or add stray text; pull the
    first {...} block out and parse it."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("No JSON object found in model response.")
    return json.loads(match.group(0))


async def check_with_llm(sms_text: str) -> dict:
    if not GROQ_API_KEY or groq_client is None:
        return {"available": False, "error": "GROQ_API_KEY not configured."}

    try:
        response = await groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": sms_text},
            ],
            temperature=0.1,
            max_tokens=120,
        )
        content = response.choices[0].message.content
        parsed = _extract_json(content)

        prediction = str(parsed.get("prediction", "")).strip().lower()
        if prediction not in ("spam", "not spam"):
            raise ValueError(f"Unexpected prediction value: {prediction!r}")

        confidence = parsed.get("confidence")
        confidence = max(0, min(100, int(confidence))) if confidence is not None else None

        return {
            "available": True,
            "prediction": prediction,
            "confidence": confidence,
            "reason": str(parsed.get("reason", "")).strip(),
            "model": GROQ_MODEL,
        }
    except Exception as e:
        err_text = str(e)
        if "401" in err_text or "authenticat" in err_text.lower():
            return {
                "available": False,
                "error": "401 Unauthorized — the Groq API key is missing or invalid. "
                         "Check .env and restart the server.",
            }
        return {"available": False, "error": f"AI check failed: {err_text}"}



def transform_text(text: str) -> str:
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(title="SMS Spam Classifier API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class UserInput(BaseModel):
    sms: Annotated[str, Field(..., min_length=1, description="Enter SMS message")]


@app.get("/")
def root():
    return RedirectResponse(url="/sms")


@app.get("/ping")
def health_check():
    return {"status": "ok"}


def blend_verdict(ml_result: dict, llm_result: dict) -> dict:
    """Combine both engines into a single verdict: 70% weight on the AI
    check, 30% on the local ML model. Falls back to ML-only if the AI
    check is unavailable."""

    def spam_probability(prediction: str, confidence) -> float:
        if confidence is None:
            return 1.0 if prediction == "spam" else 0.0
        return confidence if prediction == "spam" else 1 - confidence

    ml_prob = spam_probability(ml_result["prediction"], ml_result.get("confidence"))

    if llm_result.get("available"):
        llm_conf = llm_result.get("confidence")
        llm_conf_frac = (llm_conf / 100) if llm_conf is not None else None
        llm_prob = spam_probability(llm_result["prediction"], llm_conf_frac)
        combined = 0.3 * ml_prob + 0.7 * llm_prob
    else:
        combined = ml_prob

    final_prediction = "spam" if combined >= 0.5 else "not spam"
    final_confidence = combined if final_prediction == "spam" else 1 - combined

    return {
        "prediction": final_prediction,
        "confidence": round(final_confidence, 3),
    }


@app.post("/predict")
async def predict_sms(data: UserInput):
    sms_text = data.sms.strip()
    if not sms_text:
        return JSONResponse(status_code=400, content={"error": "SMS text cannot be empty."})

    # --- ML classifier (your original model) ---
    try:
        transformed = transform_text(sms_text)
        vector_input = vectorizer.transform([transformed])

        raw_result = model1.predict(vector_input)[0]
        is_spam = int(raw_result) == 1

        ml_confidence = None
        if hasattr(model1, "predict_proba"):
            ml_confidence = round(float(max(model1.predict_proba(vector_input)[0])), 3)

        ml_result = {
            "prediction": "spam" if is_spam else "not spam",
            "confidence": ml_confidence,
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"ML prediction failed: {e}"})

    # --- Second opinion (OpenRouter, kept internal) ---
    llm_result = await check_with_llm(sms_text)

    verdict = blend_verdict(ml_result, llm_result)
    return JSONResponse(status_code=200, content=verdict)


# --------------------------------------------------
# Frontend
# --------------------------------------------------
@app.get("/sms", response_class=HTMLResponse)
def serve_frontend():
    return HTMLResponse(content=FRONTEND_HTML)


FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Signal Desk — SMS Spam Classifier</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root{
    --paper:#EEF1F0;
    --card:#FFFFFF;
    --ink:#16233B;
    --teal:#2F6F6B;
    --teal-light:#5C9C97;
    --spam:#C0483B;
    --safe:#3E7D5A;
    --line:#D8DEDC;
    --shadow: rgba(22,35,59,0.08);
  }
  *{ box-sizing:border-box; }
  html,body{ margin:0; padding:0; }
  body{
    min-height:100vh;
    background: var(--paper);
    color: var(--ink);
    font-family:'Inter', sans-serif;
    display:flex;
    align-items:center;
    justify-content:center;
    padding: 24px;
    position: relative;
    overflow-x: hidden;
  }
  /* Decorative backdrop: soft dot grid + faint floating message/shield icons,
     so the page doesn't feel like an empty form. */
  body::before{
    content:"";
    position: fixed;
    inset: 0;
    z-index: 0;
    background-image: radial-gradient(circle at 1px 1px, rgba(22,35,59,0.07) 1px, transparent 1px);
    background-size: 22px 22px;
  }
  .bg-art{
    position: fixed;
    inset: 0;
    z-index: 0;
    overflow: hidden;
    pointer-events: none;
  }
  .bg-art svg{ position:absolute; opacity: 0.5; }
  .card{ position: relative; z-index: 1; }

  .hero-icon{
    width: 52px;
    height: 52px;
    margin-bottom: 14px;
    color: var(--teal);
  }
  .card{
    width:100%;
    max-width: 560px;
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: clamp(24px, 5vw, 40px);
    box-shadow: 0 16px 40px var(--shadow);
  }
  .eyebrow{
    font-family:'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--teal);
    display:flex;
    align-items:center;
    gap: 8px;
    margin-bottom: 10px;
  }
  .eyebrow-dot{
    width:7px; height:7px; border-radius:50%;
    background: var(--teal);
  }
  h1{
    font-family:'Space Grotesk', sans-serif;
    font-size: 1.7rem;
    margin: 0 0 6px;
  }
  .sub{
    color:#59625d;
    font-size: 0.92rem;
    margin: 0 0 26px;
    line-height:1.5;
  }
  textarea{
    width:100%;
    min-height: 130px;
    resize: vertical;
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 14px;
    font-family:'Inter', sans-serif;
    font-size: 0.95rem;
    color: var(--ink);
    background: #FBFCFB;
    transition: border-color .15s ease, box-shadow .15s ease;
  }
  textarea:focus{
    outline:none;
    border-color: var(--teal-light);
    box-shadow: 0 0 0 3px rgba(47,111,107,0.12);
  }
  .row{
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-top:8px;
    margin-bottom: 20px;
  }
  .char-count{
    font-family:'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: #8a9490;
  }
  .examples{
    display:flex;
    gap:8px;
    flex-wrap:wrap;
  }
  .example-chip{
    font-family:'JetBrains Mono', monospace;
    font-size: 0.68rem;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: transparent;
    color: #5c655f;
    cursor:pointer;
    transition: border-color .15s ease, color .15s ease;
  }
  .example-chip:hover{ border-color: var(--teal-light); color: var(--teal); }

  .check-btn{
    width:100%;
    padding: 13px 18px;
    border: none;
    border-radius: 9px;
    background: var(--teal);
    color: #fff;
    font-family:'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.98rem;
    cursor:pointer;
    display:flex;
    align-items:center;
    justify-content:center;
    gap: 10px;
    transition: background .15s ease;
  }
  .check-btn:hover:not(:disabled){ background: #24534f; }
  .check-btn:disabled{ background:#a9b3af; cursor:not-allowed; }

  .signal-bars{ display:flex; align-items:flex-end; gap:3px; height:16px; }
  .signal-bars span{
    display:block; width:4px; background: currentColor; border-radius:1px;
    opacity: 0.5;
  }
  .signal-bars span:nth-child(1){ height:40%; }
  .signal-bars span:nth-child(2){ height:65%; }
  .signal-bars span:nth-child(3){ height:100%; }
  .signal-bars span:nth-child(4){ height:65%; }
  .check-btn.scanning .signal-bars span{
    animation: bar-pulse 0.9s ease-in-out infinite;
  }
  .check-btn.scanning .signal-bars span:nth-child(2){ animation-delay: 0.12s; }
  .check-btn.scanning .signal-bars span:nth-child(3){ animation-delay: 0.24s; }
  .check-btn.scanning .signal-bars span:nth-child(4){ animation-delay: 0.36s; }
  @keyframes bar-pulse{
    0%,100%{ opacity:0.35; transform: scaleY(0.6); }
    50%{ opacity:1; transform: scaleY(1); }
  }

  #result-area{ margin-top: 22px; }
  .result-card{
    border-radius: 10px;
    padding: 18px 20px;
    display:none;
  }
  .result-card.show{ display:block; }
  .result-card.spam{ background: rgba(192,72,59,0.07); border: 1px solid rgba(192,72,59,0.28); }
  .result-card.safe{ background: rgba(62,125,90,0.07); border: 1px solid rgba(62,125,90,0.28); }
  .result-card.error{ background: rgba(192,72,59,0.06); border: 1px dashed var(--spam); color: var(--spam); font-size:0.88rem; }

  .result-head{
    display:flex;
    align-items:center;
    justify-content:space-between;
  }
  .result-label{
    font-family:'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 600;
  }
  .result-card.spam .result-label{ color: var(--spam); }
  .result-card.safe .result-label{ color: var(--safe); }

  .result-tag{
    font-family:'JetBrains Mono', monospace;
    font-size: 0.65rem;
    text-transform:uppercase;
    letter-spacing: 0.08em;
    padding: 4px 9px;
    border-radius: 999px;
  }
  .result-card.spam .result-tag{ background: var(--spam); color:#fff; }
  .result-card.safe .result-tag{ background: var(--safe); color:#fff; }

  .confidence-row{ margin-top: 14px; }
  .confidence-label{
    font-family:'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b746f;
    display:flex;
    justify-content:space-between;
    margin-bottom: 6px;
  }
  .meter{
    height: 7px;
    border-radius: 999px;
    background: rgba(22,35,59,0.08);
    overflow:hidden;
  }
  .meter-fill{
    height:100%;
    border-radius: 999px;
    width:0%;
    transition: width .5s ease;
  }
  .result-card.spam .meter-fill{ background: var(--spam); }
  .result-card.safe .meter-fill{ background: var(--safe); }


  .foot-note{
    margin-top: 18px;
    font-size: 0.75rem;
    color: #8a9490;
    text-align:center;
  }
</style>
</head>
<body>

<div class="bg-art" aria-hidden="true">
  <svg width="140" height="140" viewBox="0 0 100 100" style="top:6%; left:4%;" fill="none">
    <rect x="15" y="25" width="70" height="50" rx="6" stroke="#16233B" stroke-width="2"/>
    <path d="M15 30 L50 55 L85 30" stroke="#16233B" stroke-width="2" fill="none"/>
  </svg>
  <svg width="110" height="110" viewBox="0 0 100 100" style="bottom:10%; right:6%;" fill="none">
    <circle cx="50" cy="50" r="34" stroke="#2F6F6B" stroke-width="2"/>
    <path d="M35 52 L46 63 L67 39" stroke="#2F6F6B" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <svg width="90" height="90" viewBox="0 0 100 100" style="top:14%; right:10%;" fill="none">
    <path d="M50 12 L88 32 V58 C88 78 70 90 50 96 C30 90 12 78 12 58 V32 Z" stroke="#16233B" stroke-width="2"/>
  </svg>
  <svg width="120" height="120" viewBox="0 0 100 100" style="bottom:6%; left:8%;" fill="none">
    <rect x="20" y="30" width="60" height="42" rx="5" stroke="#2F6F6B" stroke-width="2"/>
    <path d="M20 34 L50 54 L80 34" stroke="#2F6F6B" stroke-width="2" fill="none"/>
  </svg>
</div>

<div class="card">
  <svg class="hero-icon" viewBox="0 0 100 100" fill="none">
    <path d="M50 8 L90 26 V52 C90 74 72 88 50 96 C28 88 10 74 10 52 V26 Z" stroke="currentColor" stroke-width="3"/>
    <path d="M33 52 L45 64 L69 38" stroke="currentColor" stroke-width="4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <div class="eyebrow"><span class="eyebrow-dot"></span>Signal Desk</div>
  <h1>SMS Spam Classifier</h1>
  <p class="sub">Paste a text message below and the model will flag whether it looks like spam.</p>

  <textarea id="smsInput" placeholder="e.g. Congratulations! You've won a free prize, click here to claim now..." maxlength="1000"></textarea>

  <div class="row">
    <span class="char-count"><span id="charCount">0</span> / 1000</span>
    <div class="examples">
      <button type="button" class="example-chip" data-text="Hey, are we still on for lunch tomorrow at 1pm?">Normal msg</button>
      <button type="button" class="example-chip" data-text="WINNER!! You have been selected to receive a $1000 Walmart gift card. Click here to claim now!!!">Spammy msg</button>
    </div>
  </div>

  <button id="checkBtn" class="check-btn" type="button">
    <span class="signal-bars"><span></span><span></span><span></span><span></span></span>
    <span id="checkBtnLabel">Check message</span>
  </button>

  <div id="result-area">
    <div id="resultCard" class="result-card">
      <div class="result-head">
        <span id="resultLabel" class="result-label">—</span>
        <span id="resultTag" class="result-tag">—</span>
      </div>
      <div id="confidenceRow" class="confidence-row" style="display:none;">
        <div class="confidence-label">
          <span>Model confidence</span>
          <span id="confidenceValue">—</span>
        </div>
        <div class="meter"><div id="meterFill" class="meter-fill"></div></div>
      </div>
    </div>
  </div>

  <p class="foot-note">Runs entirely on-device and via a secure model check — no message content is stored.</p>
</div>

<script>
  const smsInput = document.getElementById("smsInput");
  const charCount = document.getElementById("charCount");
  const checkBtn = document.getElementById("checkBtn");
  const checkBtnLabel = document.getElementById("checkBtnLabel");
  const resultCard = document.getElementById("resultCard");

  smsInput.addEventListener("input", () => {
    charCount.textContent = smsInput.value.length;
  });

  document.querySelectorAll(".example-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      smsInput.value = chip.dataset.text;
      charCount.textContent = smsInput.value.length;
      smsInput.focus();
    });
  });

  function resetResult() {
    resultCard.className = "result-card";
  }

  function showError(message) {
    resetResult();
    resultCard.classList.add("show", "error");
    resultCard.innerHTML = `<div class="result-label">${message}</div>`;
  }

  async function checkMessage() {
    const sms = smsInput.value.trim();
    if (!sms) {
      smsInput.focus();
      return;
    }

    resetResult();
    checkBtn.disabled = true;
    checkBtn.classList.add("scanning");
    checkBtnLabel.textContent = "Scanning…";

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sms }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Unable to get a prediction.");
      }

      const isSpam = data.prediction === "spam";
      const confidencePct = data.confidence !== null && data.confidence !== undefined
        ? Math.round(data.confidence * 100)
        : null;

      resultCard.innerHTML = `
        <div class="result-head">
          <span class="result-label">${isSpam ? "Likely spam" : "Looks safe"}</span>
          <span class="result-tag">${data.prediction}</span>
        </div>
        ${confidencePct !== null ? `
          <div class="confidence-row">
            <div class="confidence-label"><span>Model confidence</span><span>${confidencePct}%</span></div>
            <div class="meter"><div class="meter-fill" style="width:${confidencePct}%"></div></div>
          </div>` : ""}
      `;
      resultCard.classList.add("show", isSpam ? "spam" : "safe");
    } catch (err) {
      showError(err.message || "Something went wrong while checking this message.");
    } finally {
      checkBtn.disabled = false;
      checkBtn.classList.remove("scanning");
      checkBtnLabel.textContent = "Check message";
    }
  }

  checkBtn.addEventListener("click", checkMessage);
  smsInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      checkMessage();
    }
  });
</script>
</body>
</html>
"""


# --------------------------------------------------
# Local dev entrypoint
# --------------------------------------------------
def open_frontend(port: int):
    try:
        webbrowser.open(f"http://127.0.0.1:{port}/sms")
    except Exception:
        pass  # headless environments (e.g. servers, containers) don't have a browser


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    # Only auto-open a browser tab when running locally, not on a deployed server.
    if not os.environ.get("RENDER") and port == 8000:
        threading.Timer(1.5, open_frontend, args=(port,)).start()
    uvicorn.run(app, host="0.0.0.0", port=port)
