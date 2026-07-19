"""Command-line entry point for running the local orchestration service."""

from __future__ import annotations

import argparse

import uvicorn

from .api import create_app
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local AI mesh-detailing orchestration service.")
    parser.add_argument("--config", help="Path to config.toml (defaults to ./config.toml when present).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--reload", action="store_true", help="Enable development reload (not for model jobs).")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    uvicorn.run(create_app(config), host=arguments.host, port=arguments.port, reload=arguments.reload)


if __name__ == "__main__":
    main()

