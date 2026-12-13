"""Portable Uvicorn entry point with Psycopg's supported Windows event loop."""

import asyncio
import sys

import uvicorn


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    config = uvicorn.Config("goavisa.api:create_app", factory=True, host="127.0.0.1", port=8004)
    # Running the server inside our loop avoids Uvicorn selecting Proactor on Windows.
    asyncio.run(uvicorn.Server(config).serve())


if __name__ == "__main__":
    main()
