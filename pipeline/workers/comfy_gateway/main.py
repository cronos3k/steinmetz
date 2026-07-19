"""Command-line entrypoint for the loopback ComfyUI detail gateway."""

from __future__ import annotations

import argparse

import uvicorn

from .app import GatewayError, create_app, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the loopback ComfyUI detail gateway")
    parser.add_argument("--config", required=True, help="Path to an immutable gateway TOML configuration")
    arguments = parser.parse_args()
    try:
        config = load_config(arguments.config)
    except GatewayError as exc:
        parser.error(exc.message)
    uvicorn.run(create_app(config), host=config.listen_host, port=config.listen_port, log_level="info")


if __name__ == "__main__":
    main()
