from __future__ import annotations

import uvicorn

from src.config import CONFIG

if __name__ == "__main__":
    print(f"MemeArena Live Paper Trading Dashboard -> http://{CONFIG.dashboard_host}:{CONFIG.dashboard_port}")
    uvicorn.run(
        "src.web.server:app",
        host=CONFIG.dashboard_host,
        port=CONFIG.dashboard_port,
        reload=False,
    )
