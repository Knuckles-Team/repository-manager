"""Console entry: serve the connector declared by this package."""

from __future__ import annotations

from scion_sdk.connector import run


def main() -> None:
    """Serve ``glebe-connector`` until the transport ends."""
    run("glebe_connector")


if __name__ == "__main__":
    main()
