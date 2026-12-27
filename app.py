"""The recommendation API. Run it with `python app.py` or `uvicorn app:app`."""

from typing import Annotated

import uvicorn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from places import COORDINATES, load_descriptions
from recommender import Recommender

# Fitting takes a fraction of a second, so the app does it at start and ships no pickled model to fall out of date.
recommender = Recommender(load_descriptions())

app = FastAPI(title="Ethiopian destination recommender")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.get("/")
def index():
    return {"message": "Hello, World"}


@app.get("/predict")
def predict_city(query: Annotated[str, Query(max_length=500)]):
    """Up to ten places as [name, [latitude, longitude]], best first."""
    return [[place, COORDINATES[place]] for place, _ in recommender.rank(query)]


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
