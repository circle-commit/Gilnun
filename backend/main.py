from contextlib import asynccontextmanager
import os
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
import uvicorn

from services.guide_service import analyze_live_scene
from services.text_service import analyze_text_scene, get_text_ocr_status, warm_text_ocr_model
from services.vision_service import warm_vision_model

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024)))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    def warm_models():
        try:
            warm_vision_model()
        except Exception as exc:
            print(f"Vision warm-up skipped: {exc}")
        try:
            warm_text_ocr_model()
        except Exception as exc:
            print(f"OCR warm-up skipped: {exc}")

    threading.Thread(target=warm_models, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.get("/health/ocr")
async def ocr_health_check():
    return await run_in_threadpool(get_text_ocr_status)


@app.post("/analyze")
async def analyze_image(
    image: UploadFile = File(...),
    mode: str = Form("live"),
):
    image_bytes = await image.read(MAX_UPLOAD_BYTES + 1)

    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image payload is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image payload is too large.")

    if mode == "text":
        return await run_in_threadpool(analyze_text_scene, image_bytes)

    if mode == "live":
        return await run_in_threadpool(analyze_live_scene, image_bytes)

    raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
