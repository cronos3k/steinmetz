"""ASGI module for `uvicorn ai_detail_pipeline.main:app`."""

from .api import create_app

app = create_app()

