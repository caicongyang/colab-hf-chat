from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from model import Classifier


@asynccontextmanager
async def lifespan(app):
    app.state.model = Classifier()
    yield


app = FastAPI(title="Hugging Face Text Classification", lifespan=lifespan)


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4096)


@app.get("/health")
def health():
    return {"status": "ready", "model": app.state.model.model_id}


@app.post("/predict")
def predict(request: PredictionRequest):
    return app.state.model.predict(request.text)
