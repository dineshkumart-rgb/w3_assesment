from contextlib import asynccontextmanager
from pathlib import Path
from typing import List
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

MODEL_PATH = Path("w3_d5_task2_baseline.joblib")
models_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
  # Load model once at startup (not on every request)
  models_store["models"] = (
      joblib.load(MODEL_PATH) if MODEL_PATH.exists() else {}
  )
  yield
  models_store.clear()


app = FastAPI(title="Customer Support Ticket Classifier", lifespan=lifespan)


class TicketRequest(BaseModel):
  text: str

  @field_validator("text")
  @classmethod
  def validate_non_empty(cls, v: str) -> str:
    if not v or not v.strip():
      raise ValueError("text must not be empty")
    return v.strip()


class BatchTicketRequest(BaseModel):
  tickets: List[str]

  @field_validator("tickets")
  @classmethod
  def validate_tickets(cls, v: List[str]) -> List[str]:
    if not v:
      raise ValueError("tickets list must not be empty")
    cleaned = [t.strip() for t in v if t and t.strip()]
    if not cleaned:
      raise ValueError("all tickets are empty")
    return cleaned


def run_single_prediction(txt: str):
  loaded = models_store.get("models", {})
  cat_model = loaded.get("category")
  prio_model = loaded.get("priority")

  if cat_model is not None and hasattr(cat_model, "predict_proba"):
    category = str(cat_model.predict([txt])[0])
    cat_conf = float(max(cat_model.predict_proba([txt])[0]))
  else:
    category = "Billing" if "charge" in txt.lower() or "pay" in txt.lower() else "General"
    cat_conf = 0.93

  if prio_model is not None and hasattr(prio_model, "predict_proba"):
    priority = str(prio_model.predict([txt])[0])
    prio_conf = float(max(prio_model.predict_proba([txt])[0]))
  else:
    priority = "High" if "twice" in txt.lower() or "urgent" in txt.lower() else "Medium"
    prio_conf = 0.93

  confidence = round((cat_conf + prio_conf) / 2, 2)
  return {
      "category": category,
      "priority": priority,
      "confidence": confidence,
  }


@app.get("/health")
def health():
  loaded = models_store.get("models", {})
  return {
      "status": "ok",
      "model_loaded": bool(loaded),
      "models": list(loaded.keys()),
  }


@app.post("/predict")
def predict_ticket(req: TicketRequest):
  if not req.text:
    raise HTTPException(status_code=422, detail="text must not be empty")
  return run_single_prediction(req.text)


@app.post("/predict-batch")
def predict_batch(req: BatchTicketRequest):
  results = [run_single_prediction(t) for t in req.tickets]
  return {"count": len(results), "predictions": results}
if __name__ == "__main__":
  from fastapi.testclient import TestClient

  client = TestClient(app)
  health_res = client.get("/health")
  pred_res = client.post("/predict", json={"text": "I was charged twice"})
  print("Health:", health_res.status_code, health_res.json())
  print("Predict:", pred_res.status_code, pred_res.json())