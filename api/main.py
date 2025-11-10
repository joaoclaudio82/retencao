from __future__ import annotations

from fastapi import FastAPI

from app.api.routes import router as api_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Retention Predictor API",
        description="API para treinamento e predição do sistema de retenção de estudantes.",
        version="1.0.0",
    )
    app.include_router(api_router, prefix="/api")
    return app


app = create_app()

