# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.predict import predict_url

app = FastAPI(
    title="Phishing URL Detector",
    version="2.0.0",
    description="Lexical phishing URL classifier with StratifiedGroupKFold validation and path-leakage hardening.",
)


class PredictRequest(BaseModel):
    url: str = Field(..., min_length=1, examples=["https://docs.python.org/3/library/urllib.parse.html"])
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    url: str
    is_phishing: bool
    phishing_probability: float
    risk_level: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model_branch": "v2-clean-build"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        result = predict_url(payload.url, threshold=payload.threshold)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Phishing URL Detector</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 700px; margin: 48px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    .card { background: #1e293b; border-radius: 12px; padding: 24px; box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
    form { display: flex; gap: 10px; margin-top: 16px; }
    input { flex: 1; padding: 12px 14px; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #fff; font-size: 15px; }
    button { padding: 12px 20px; border-radius: 8px; border: 0; background: #38bdf8; color: #0f172a; font-weight: 700; cursor: pointer; }
    .result { margin-top: 20px; padding: 16px; border-radius: 8px; background: #0f172a; display: none; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 13px; }
    .high { background: #7f1d1d; color: #fecaca; }
    .medium { background: #78350f; color: #fde68a; }
    .low { background: #14532d; color: #bbf7d0; }
    .note { margin-top: 14px; font-size: 12px; color: #94a3b8; line-height: 1.5; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Phishing URL Detector</h1>
    <p>Score lexical and structural risk using the v2 Random Forest model (<code>models/phishing_model.joblib</code>).</p>
    <form id="scan-form">
      <input id="url-input" type="text" placeholder="https://docs.python.org/3/library/urllib.parse.html" required />
      <button type="submit">Scan URL</button>
    </form>
    <div id="result" class="result"></div>
    <p class="note">
      Note: v2 lexical baseline trained on PhishTank, Tranco, and benign path URLs (<code>balanced_urls.csv</code>) without <code>uses_https</code>. Always verify suspicious links manually.
    </p>
  </div>
  <script>
    const form = document.getElementById("scan-form");
    const input = document.getElementById("url-input");
    const box = document.getElementById("result");

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      box.style.display = "block";
      box.innerHTML = "Scanning...";
      try {
        const res = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url: input.value })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Request failed");
        const cls = data.risk_level.toLowerCase();
        box.innerHTML = `
          <div><span class="badge ${cls}">${data.is_phishing ? "PHISHING" : "LIKELY SAFE"}</span> — Risk: <strong>${data.risk_level}</strong></div>
          <div style="margin-top:8px;">Probability: <strong>${(data.phishing_probability * 100).toFixed(2)}%</strong></div>
          <div style="margin-top:4px; word-break:break-all; color:#94a3b8;">${data.url}</div>
        `;
      } catch (err) {
        box.innerHTML = `<span style="color:#fca5a5;">Error: ${err.message}</span>`;
      }
    });
  </script>
</body>
</html>
"""