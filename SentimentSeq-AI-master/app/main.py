
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.models.model_loader import (
    load_models,
    get_rnn_model,
    get_lstm_model,
)
from app.models.relevance_loader import (
    load_relevance_model,
    get_relevance_model,
)
from app.services.authentication import get_current_user
from app.utils.preprocessing import preprocess_review


# --------------------------------------------------
# Application lifespan: Load trained models at startup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting SentimentSeq AI API...")

    load_models()
    load_relevance_model()

    print("SentimentSeq AI API is ready!")

    yield

    print("Shutting down SentimentSeq AI API...")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="SentimentSeq AI API",
    description=(
        "IMDb movie review sentiment classification "
        "using Simple RNN and LSTM models."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# Request schema
# --------------------------------------------------

class ReviewRequest(BaseModel):
    review: str = Field(
        min_length=1,
        max_length=10000,
        description="Movie review text for sentiment prediction.",
    )


# --------------------------------------------------
# Shared prediction function
# --------------------------------------------------

def generate_prediction(review: str, model, model_name: str):
    """
    Preprocess a movie review and generate sentiment prediction.
    """

    cleaned_review = review.strip()

    if not cleaned_review:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid movie review.",
        )

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"{model_name} model is not available.",
        )

    try:
        # Convert review into the trained IMDb input format
        processed_review = preprocess_review(cleaned_review)

        # Generate positive sentiment probability
        probability = float(
            model.predict(processed_review, verbose=0)[0][0]
        )

        # Calculate negative sentiment probability
        negative_probability = 1.0 - probability

        # Determine final sentiment
        sentiment = (
            "Positive" if probability >= 0.5 else "Negative"
        )

        return {
            "model": model_name,
            "sentiment": sentiment,
            "positive_probability": round(probability, 4),
            "negative_probability": round(negative_probability, 4),
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"{model_name} prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the review.",
        )


# --------------------------------------------------
# Root endpoint
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).resolve().parents[1] / "static" / "index.html")


@app.get("/config")
def public_config():
    """Public values the browser needs for Supabase login."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    return {
        "url": os.getenv("SUPABASE_URL", ""),
        "key": os.getenv("SUPABASE_PUBLISHABLE_KEY", ""),
    }


@app.get("/api")
def root():
    return {
        "message": "Welcome to SentimentSeq AI API",
        "status": "running",
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "SentimentSeq AI API",
    }


# --------------------------------------------------
# Authentication test endpoint
# --------------------------------------------------

@app.get("/auth-test")
def authentication_test(
    current_user: dict = Depends(get_current_user),
):
    return {
        "message": "Authentication successful",
        "user_id": current_user.get("sub"),
        "role": current_user.get("role"),
    }


# --------------------------------------------------
# Simple RNN prediction endpoint
# --------------------------------------------------

@app.post("/predict/rnn", dependencies=[Depends(get_current_user)])
def predict_rnn(request: ReviewRequest):
    return generate_prediction(
        review=request.review,
        model=get_rnn_model(),
        model_name="Simple RNN",
    )


# --------------------------------------------------
# LSTM prediction endpoint
# --------------------------------------------------

@app.post("/predict/lstm", dependencies=[Depends(get_current_user)])
def predict_lstm(request: ReviewRequest):
    return generate_prediction(
        review=request.review,
        model=get_lstm_model(),
        model_name="LSTM",
    )


# --------------------------------------------------
# Movie review relevance prediction endpoint
# --------------------------------------------------

@app.post("/predict/relevance", dependencies=[Depends(get_current_user)])
def predict_relevance(request: ReviewRequest):
    cleaned_review = request.review.strip()

    if not cleaned_review:
        raise HTTPException(
            status_code=400,
            detail="Please enter some text.",
        )

    model = get_relevance_model()

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Relevance classifier is not available.",
        )

    try:
        probabilities = model.predict_proba([cleaned_review])[0]

        unrelated_probability = float(probabilities[0])
        movie_related_probability = float(probabilities[1])

        is_movie_related = movie_related_probability >= 0.5

        return {
            "model": "Movie Review Relevance Classifier",
            "is_movie_related": is_movie_related,
            "relevance": (
                "Movie-related" if is_movie_related else "Unrelated"
            ),
            "movie_related_probability": round(
                movie_related_probability, 4
            ),
            "unrelated_probability": round(
                unrelated_probability, 4
            ),
            "message": (
                "Text accepted for sentiment analysis."
                if is_movie_related
                else "Please enter a movie review."
            ),
        }

    except Exception as error:
        print(f"Relevance prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while checking review relevance.",
        )


# --------------------------------------------------
# Combined prediction endpoint
# Relevance → Simple RNN + LSTM
# --------------------------------------------------

@app.post("/predict", dependencies=[Depends(get_current_user)])
def predict_combined(request: ReviewRequest):

    cleaned_review = request.review.strip()

    if not cleaned_review:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid movie review.",
        )

    relevance_model = get_relevance_model()

    if relevance_model is None:
        raise HTTPException(
            status_code=503,
            detail="Relevance classifier is not available.",
        )

    try:
        # Step 1: Check review relevance
        probabilities = relevance_model.predict_proba(
            [cleaned_review]
        )[0]

        unrelated_probability = float(probabilities[0])
        movie_related_probability = float(probabilities[1])

        is_movie_related = movie_related_probability >= 0.5

        # Step 2: Reject unrelated text
        if not is_movie_related:
            return {
                "success": True,
                "is_movie_related": False,
                "relevance": "Unrelated",
                "movie_related_probability": round(
                    movie_related_probability, 4
                ),
                "unrelated_probability": round(
                    unrelated_probability, 4
                ),
                "message": "Please enter a movie review.",
                "predictions": None,
            }

        # Step 3: Run Simple RNN
        rnn_result = generate_prediction(
            review=cleaned_review,
            model=get_rnn_model(),
            model_name="Simple RNN",
        )

        # Step 4: Run LSTM
        lstm_result = generate_prediction(
            review=cleaned_review,
            model=get_lstm_model(),
            model_name="LSTM",
        )

        # Step 5: Return all predictions
        return {
            "success": True,
            "is_movie_related": True,
            "relevance": "Movie-related",
            "movie_related_probability": round(
                movie_related_probability, 4
            ),
            "unrelated_probability": round(
                unrelated_probability, 4
            ),
            "message": "Review successfully analyzed.",
            "predictions": {
                "rnn": rnn_result,
                "lstm": lstm_result,
            },
        }

    except HTTPException:
        raise

    except Exception as error:
        print(f"Combined prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while analyzing the review.",
        )
