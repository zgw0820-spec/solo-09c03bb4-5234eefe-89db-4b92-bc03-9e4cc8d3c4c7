"""FastAPI application exposing the re-scoring service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from .config import Settings
from .imaging import ImageDecodeError, decode_job
from .model import Card
from .scheduler import Job
from .service import JobService

logger = logging.getLogger("app.api")


class ImageScore(BaseModel):
    index: int
    id: str
    status: str
    score: float | None = None
    error: str | None = None


class JobResponse(BaseModel):
    job_id: str
    status: str
    total: int
    completed: int
    errors: int | None = None
    results: list[ImageScore] | None = None


class SubmitResponse(BaseModel):
    job_id: str
    status: str
    total: int
    poll_url: str


def _to_response(state) -> JobResponse:
    results = None
    if state.results is not None:
        results = [ImageScore(**item) for item in state.results]
    return JobResponse(
        job_id=state.job_id,
        status=state.status.value,
        total=state.total,
        completed=state.completed,
        errors=sum(1 for r in (state.results or []) if r["status"] == "error")
        if state.results is not None
        else None,
        results=results,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    card = Card(pixel_limit=settings.pixel_limit)
    service = JobService(card)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.start()
        logger.info("card online: pixel_limit=%d px", settings.pixel_limit)
        try:
            yield
        finally:
            service.stop()
            logger.info("card offline")

    app = FastAPI(
        title="Grayscale crop re-scoring",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.settings = settings

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "pixel_limit": settings.pixel_limit}

    @app.post("/jobs", response_model=SubmitResponse, status_code=202)
    async def submit_job(
        images: list[UploadFile] | None = File(default=None),
        job_id: str | None = Form(default=None),
    ) -> SubmitResponse:
        parts: list[tuple[str, bytes]] = []
        for upload in images or []:
            raw = await upload.read()
            parts.append((upload.filename or "image", raw))
        if not parts:
            raise HTTPException(status_code=400, detail="no images were uploaded")
        try:
            decoded = decode_job(job_id, parts)
        except ImageDecodeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job = Job(
            job_id=decoded.job_id,
            images=[item.array for item in decoded.images],
            image_ids=[item.image_id for item in decoded.images],
        )
        try:
            state = service.submit(job)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return SubmitResponse(
            job_id=state.job_id,
            status=state.status.value,
            total=state.total,
            poll_url=f"/jobs/{state.job_id}",
        )

    @app.get("/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        state = service.get(job_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"unknown job {job_id!r}")
        return _to_response(state)

    @app.get("/jobs", response_model=list[JobResponse])
    def list_jobs() -> list[JobResponse]:
        return [_to_response(state) for state in service.list_jobs()]

    return app


def build_default_app() -> FastAPI:
    """Factory used by ``uvicorn --factory`` and the module-level ``app``."""
    return create_app()


app = build_default_app()
