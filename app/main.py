
import json
import sys
from pathlib import Path
from contextlib import asynccontextmanager

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# --------------------------------------------------
# SUPPORT SERVICES AND GUARDRAILS
# --------------------------------------------------

from src.support_service import answer_support
from guardrails.input_guard import detect_input
from guardrails.output_guard import sanitize_output


# --------------------------------------------------
# LOAD MODELS ON APPLICATION STARTUP
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    eta_path = ROOT / "models" / "eta_pipeline.joblib"
    cancel_path = ROOT / "models" / "cancel_pipeline.joblib"
    threshold_path = ROOT / "models" / "cancel_threshold.json"

    try:
        app.state.eta_pipeline = joblib.load(eta_path)
        app.state.cancel_pipeline = joblib.load(cancel_path)

        with open(threshold_path, encoding="utf-8") as f:
            threshold_data = json.load(f)

        app.state.cancel_threshold = float(
            threshold_data["threshold"]
        )

        print("ETA pipeline loaded successfully.")
        print("Cancellation pipeline loaded successfully.")
        print(
            "Cancellation threshold:",
            app.state.cancel_threshold
        )

        yield

    finally:
        print("API application shutting down.")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Zomato Order Intelligence API",
    description=(
        "Delivery-time prediction, cancellation-risk "
        "prediction and policy-based customer support."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

class OrderRequest(BaseModel):

    restaurant_id: int = Field(gt=0)

    order_ts: str = Field(min_length=1)

    city: str = Field(min_length=1)

    items: int = Field(gt=0)

    order_value_inr: float = Field(ge=0)

    distance_km: float = Field(ge=0)

    prep_time_min: float = Field(ge=0)

    rider_load: float = Field(ge=0)

    weather: str = Field(min_length=1)

    payment_mode: str = Field(min_length=1)

    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):

    question: str = Field(min_length=1, max_length=2000)


# --------------------------------------------------
# CONVERT REQUEST INTO MODEL INPUT
# --------------------------------------------------

def prepare_order_data(order: OrderRequest):

    data = order.model_dump()

    return pd.DataFrame([data])


# --------------------------------------------------
# GET /
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Zomato Order Intelligence API",
        "version": "1.0.0",
        "documentation": "/docs"
    }


# --------------------------------------------------
# GET /health
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# --------------------------------------------------
# GET /info
# --------------------------------------------------

@app.get("/info")
def model_info():

    return {
        "project": "Zomato Order Intelligence Platform",
        "models": [
            "ETA Regression Pipeline",
            "Cancellation Logistic Regression Pipeline",
            "Policy-based RAG Support Assistant"
        ],
        "cancellation_threshold": 0.10,
        "support_method": "TF-IDF and BM25 retrieval with deterministic policy response"
    }


# --------------------------------------------------
# POST /predict/eta
# --------------------------------------------------

@app.post("/predict/eta")
def predict_eta(
    order: OrderRequest,
    request: Request
):

    try:

        input_data = prepare_order_data(order)

        pipeline = request.app.state.eta_pipeline

        prediction = pipeline.predict(input_data)

        eta = float(prediction[0])

        return {
            "predicted_delivery_time_min": eta,
            "unit": "minutes"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"ETA prediction failed: {str(e)}"
        )


# --------------------------------------------------
# POST /predict/cancel-risk
# --------------------------------------------------

@app.post("/predict/cancel-risk")
def predict_cancel_risk(
    order: OrderRequest,
    request: Request
):

    try:

        input_data = prepare_order_data(order)

        pipeline = request.app.state.cancel_pipeline

        probabilities = pipeline.predict_proba(input_data)[0]

        classes = list(pipeline.classes_)

        positive_index = classes.index(1)

        cancel_probability = float(
            probabilities[positive_index]
        )

        threshold = request.app.state.cancel_threshold

        cancellation_risk = (
            cancel_probability >= threshold
        )

        return {
            "cancellation_probability": cancel_probability,
            "decision_threshold": threshold,
            "cancellation_risk": cancellation_risk,
            "risk_label": (
                "high" if cancellation_risk else "low"
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Cancellation prediction failed: {str(e)}"
        )


# --------------------------------------------------
# POST /support/ask
# --------------------------------------------------

@app.post("/support/ask")
def support_ask(support: SupportRequest):

    question = support.question.strip()

    if not question:

        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    # LEVEL 1 AND LEVEL 2 INPUT GUARDRAILS

    guardrail_result = detect_input(question)

    if guardrail_result["blocked"]:

        return {
            "answer": (
                "I cannot process that request. "
                "Please ask a question related to customer support."
            ),
            "refused": True,
            "guardrail_decision": "BLOCK",
            "retrieved_doc_id": None
        }

    try:

        # RETRIEVE POLICY AND GENERATE DETERMINISTIC RESPONSE

        result = answer_support(question)

        # OUTPUT GUARDRAIL

        safe_answer = sanitize_output(result["answer"])

        return {
            "answer": safe_answer,
            "similarity": result["similarity"],
            "retrieved_doc_id": result["retrieved_doc_id"],
            "refused": result["refused"],
            "guardrail_decision": "ALLOW"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Support assistant failed: {str(e)}"
        )
