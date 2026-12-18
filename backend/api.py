"""HTTP API for the emotion model, and the web app that uses it.

    uvicorn backend.api:app --host 0.0.0.0 --port 8000

GET  /health    is the model loaded
GET  /info      model details and its score on the locked Egyptian test set
POST /analyse   whole-clip result, 2 s timeline, angry and other emotional moments, in one call (the web app uses this)
POST /predict   whole-clip result only
POST /timeline  2 s timeline only

The Flutter web app (frontend/, built to frontend/build/web) is served at / when it has been built.
"""

import os
import shutil
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.inference import EmotionModel, UnreadableAudio

MAX_SEC = 300
MAX_BYTES = 60 * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.environ.get("WEB_DIR", os.path.join(os.path.dirname(HERE), "frontend", "build", "web"))

app = FastAPI(title="Egyptian emotion API")
# The Flutter dev server runs on another port; the built app is served from this one.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
model = EmotionModel(os.environ.get("EMOTION_BUNDLE", "models/emotion_bundle"), use_text=os.environ.get("USE_TEXT") == "1")


def save(upload):
    suffix = os.path.splitext(upload.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        shutil.copyfileobj(upload.file, f)
    if os.path.getsize(f.name) > MAX_BYTES:
        os.remove(f.name)
        raise HTTPException(413, f"The file is larger than {MAX_BYTES // 2**20} MB.")
    return f.name


def run(upload, fn):
    path = save(upload)
    try:
        return fn(path)
    except UnreadableAudio as e:
        raise HTTPException(415, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(415, "This file could not be read as audio. Use wav, mp3, m4a, ogg or webm.")
    finally:
        os.remove(path)


@app.get("/health")
def health():
    return {"status": "ok", "labels": model.labels, "text_branch": model.use_text}


@app.get("/info")
def info():
    return {**model.info(), "max_seconds": MAX_SEC}


@app.post("/analyse")
def analyse(file: UploadFile = File(...)):
    return run(file, lambda path: model.analyse(path, max_sec=MAX_SEC))


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    return run(file, model.predict_clip)


@app.post("/timeline")
def timeline(file: UploadFile = File(...)):
    return run(file, model.timeline)


if os.path.isdir(WEB):
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
