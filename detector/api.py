"""HTTP API for a website front end.

  uvicorn detector.api:app --port 8000
  curl -F file=@note.opus http://localhost:8000/analyze

Set DVD_ORIGINS to the site's origin(s), comma separated, to allow browser calls.
Uploads are analysed in memory and not stored.
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from detector.predict import AudioError, Predictor

MAX_BYTES = 15 * 1024 * 1024
state = {}


@asynccontextmanager
async def lifespan(_):
    state["predictor"] = Predictor(os.environ.get("DVD_MODEL_DIR", "models/detector"))
    yield
    state.clear()


app = FastAPI(title="Deep Voice Defender", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o for o in os.environ.get("DVD_ORIGINS", "").split(",") if o],
                   allow_methods=["POST", "GET"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": "predictor" in state}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 15 MB.")
    try:
        return await run_in_threadpool(state["predictor"], data)
    except AudioError as e:
        raise HTTPException(422, str(e)) from None
