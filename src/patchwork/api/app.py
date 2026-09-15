from fastapi import FastAPI

from patchwork import __version__
from patchwork.api.routes import health, tools, webhooks


def create_app() -> FastAPI:
    app = FastAPI(
        title="Patchwork",
        version=__version__,
        summary="GitHub triage agent: ingest, localize, dedupe, report.",
    )
    app.include_router(health.router)
    app.include_router(webhooks.router)
    app.include_router(tools.router)
    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("patchwork.api.app:app", host="0.0.0.0", port=8000, reload=False)  # noqa: S104
