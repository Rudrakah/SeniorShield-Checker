"""FastAPI application exposing /analyze-message and serving the SeniorShield UI."""

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import settings
from backend.inference import (
    InferenceMode,
    ModelRunResult,
    resolve_effective_mode,
    run_base_comparison,
    run_finetuned_inference,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="SeniorShield AI — SMS & WhatsApp Scam Detector",
    description=(
        "Hackathon backend powered by an Adaption Labs dataset and Tiny Autoscientist "
        "fine-tuned model (<3B) to protect elderly users from SMS & WhatsApp scams."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    """Request payload for /analyze-message."""

    message: str = Field(..., min_length=1, max_length=4000, description="SMS or WhatsApp message text")
    compare_base: bool = Field(default=False, description="Whether to include base model comparison")
    mode: InferenceMode | None = Field(default=None, description="Optional override: demo | hf_api | local_peft")
    finetuned_model_id: str | None = Field(default=None, description="Optional Hugging Face model/adapter ID")
    base_model_id: str | None = Field(default=None, description="Optional base model ID for comparison")
    hf_token: str | None = Field(default=None, description="Optional Hugging Face API token")


class ModelVerdictPayload(BaseModel):
    """Structured verdict details returned to the frontend."""

    verdict: Literal["SCAM", "SAFE", "UNKNOWN"]
    explanation: str
    action_step: str
    raw_output: str
    latency_ms: int
    model_id: str
    mode: InferenceMode
    simulated: bool
    sentence_count: int
    has_strict_tag: bool


class AnalyzeResponse(BaseModel):
    """Response payload for /analyze-message."""

    finetuned: ModelVerdictPayload
    base_model: ModelVerdictPayload | None = None


def _to_payload(result: ModelRunResult) -> ModelVerdictPayload:
    raw = result.parsed.raw_output
    has_strict_tag = raw.lstrip().upper().startswith(("[SCAM]", "[SAFE]"))
    body = raw.replace("[SCAM]", "").replace("[SAFE]", "").strip()
    sentence_count = len([s for s in body.replace("!", ".").replace("?", ".").split(".") if s.strip()])
    return ModelVerdictPayload(
        verdict=result.parsed.verdict,
        explanation=result.parsed.explanation,
        action_step=result.parsed.action_step,
        raw_output=raw,
        latency_ms=result.latency_ms,
        model_id=result.model_id,
        mode=result.mode,
        simulated=result.simulated,
        sentence_count=sentence_count,
        has_strict_tag=has_strict_tag,
    )


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the senior-citizen-friendly web interface."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_path)


@app.get("/health")
async def health_check() -> dict[str, str | bool]:
    """Report active inference configuration for UI status badge."""
    effective_mode = resolve_effective_mode(None, settings.finetuned_model_id)
    return {
        "status": "ok",
        "configured_mode": settings.inference_mode,
        "effective_mode": effective_mode,
        "finetuned_model_id": settings.finetuned_model_id,
        "base_model_id": settings.base_model_id,
        "has_hf_token": bool(settings.hf_token.strip()),
    }


@app.post("/analyze-message", response_model=AnalyzeResponse)
async def analyze_message(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Classify an incoming SMS/WhatsApp message as [SCAM] or [SAFE]."""
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    try:
        finetuned_result = await run_finetuned_inference(
            message=message,
            mode=payload.mode,
            model_id=payload.finetuned_model_id,
            hf_token=payload.hf_token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    base_payload: ModelVerdictPayload | None = None
    if payload.compare_base:
        base_result = await run_base_comparison(
            message=message,
            mode=finetuned_result.mode,
            base_model_id=payload.base_model_id,
            hf_token=payload.hf_token,
        )
        base_payload = _to_payload(base_result)

    return AnalyzeResponse(
        finetuned=_to_payload(finetuned_result),
        base_model=base_payload,
    )
