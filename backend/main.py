from contextlib import asynccontextmanager
import os
import threading

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
import uvicorn

from services.guide_service import analyze_live_scene
from services.scene_qa_service import SceneQAError, describe_scene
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


@app.post("/ask-scene")
async def ask_scene_endpoint(
    request: Request,
    image: UploadFile = File(...),
    question: str | None = Form(None),
    detector_hint: str | None = Form(None),
    x_device_id: str | None = Header(default=None),
    x_user_gemini_key: str | None = Header(default=None),
):
    image_bytes = await image.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image payload is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image payload is too large.")

    client_host = request.client.host if request.client else "anonymous"
    device_key = (x_device_id or "").strip() or client_host
    mime_type = (image.content_type or "image/jpeg").strip() or "image/jpeg"

    try:
        return await run_in_threadpool(
            describe_scene,
            image_bytes,
            mime_type=mime_type,
            question=question,
            detector_hint=detector_hint,
            device_id=device_key,
            user_api_key=x_user_gemini_key,
        )
    except SceneQAError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
