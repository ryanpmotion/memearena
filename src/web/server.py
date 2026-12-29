from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.config import CONFIG
from src.engine.major_engine import MAJOR_DB_PATH, MAJOR_REMOTE_STATE, MajorArenaEngine
from src.engine.paper_trader import PaperTradingEngine
from src.engine.state_sync import backup_db_to_github, is_sync_configured, restore_db_from_github
from src.security.sanitizer import sanitize_untrusted_text

STATIC_DIR = Path(__file__).resolve().parent / "static"
# Restore persisted SQLite DBs from GitHub `state` branch BEFORE opening engines
restore_db_from_github(CONFIG.db_path)
restore_db_from_github(MAJOR_DB_PATH, remote_path=MAJOR_REMOTE_STATE)
engine = PaperTradingEngine(CONFIG)
major_engine = MajorArenaEngine(MAJOR_DB_PATH)
_bg_task: asyncio.Task[None] | None = None
_exit_task: asyncio.Task[None] | None = None
_sync_task: asyncio.Task[None] | None = None
_major_task: asyncio.Task[None] | None = None


async def _poll_loop() -> None:
    # Run first live cycle immediately on startup
    await asyncio.sleep(0.5)
    while True:
        try:
            if engine.running:
                await engine.run_cycle()
        except Exception as exc:
            engine.last_error = str(exc)[:200]
        await asyncio.sleep(CONFIG.poll_interval_seconds)


async def _fast_exit_loop() -> None:
    """Fast 8s exit monitor decoupled from 35s discovery to cut stop-loss gap risk."""
    await asyncio.sleep(3.0)
    while True:
        try:
            if engine.running:
                await engine.run_exit_monitor()
        except Exception as exc:
            engine.last_error = str(exc)[:200]
        await asyncio.sleep(CONFIG.fast_exit_interval_seconds)


async def _major_poll_loop() -> None:
    """Independent poll loop for MajorArena (/major); checks every 5 minutes."""
    await asyncio.sleep(5.0)
    while True:
        try:
            if major_engine.running:
                await major_engine.run_cycle()
        except Exception as exc:
            major_engine.last_error = str(exc)[:200]
        await asyncio.sleep(300.0)


async def _state_sync_loop() -> None:
    """Persist SQLite DBs every 5 min to GitHub `state` branch (free persistent storage)."""
    if not is_sync_configured():
        return
    await asyncio.sleep(60.0)
    while True:
        try:
            await asyncio.to_thread(backup_db_to_github, CONFIG.db_path)
            await asyncio.to_thread(backup_db_to_github, MAJOR_DB_PATH, MAJOR_REMOTE_STATE)
        except Exception:
            pass
        await asyncio.sleep(300.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _bg_task, _exit_task, _sync_task, _major_task
    _bg_task = asyncio.create_task(_poll_loop())
    _exit_task = asyncio.create_task(_fast_exit_loop())
    _sync_task = asyncio.create_task(_state_sync_loop())
    _major_task = asyncio.create_task(_major_poll_loop())
    try:
        yield
    finally:
        for t in (_bg_task, _exit_task, _sync_task, _major_task):
            if t:
                t.cancel()
        if is_sync_configured():
            await asyncio.to_thread(backup_db_to_github, CONFIG.db_path)
            await asyncio.to_thread(backup_db_to_github, MAJOR_DB_PATH, MAJOR_REMOTE_STATE)
        await engine.close()
        await major_engine.close()


app = FastAPI(title="MemeArena — Live Solana Paper Trading", lifespan=lifespan)


class InjectionTestRequest(BaseModel):
    text: str = Field(..., max_length=4000)


class WalletAddRequest(BaseModel):
    address: str = Field(..., min_length=32, max_length=48)
    label: str = Field(..., min_length=1, max_length=40)
    weight: float = Field(default=1.0, ge=0.1, le=2.0)


class ToggleRequest(BaseModel):
    enabled: bool


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/major")
async def major_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "major.html")


@app.get("/api/major/state")
async def get_major_state() -> dict[str, Any]:
    return major_engine.get_snapshot()


@app.post("/api/major/poll")
async def force_major_poll() -> dict[str, Any]:
    return await major_engine.run_cycle()


@app.post("/api/major/running")
async def set_major_running(req: ToggleRequest) -> dict[str, Any]:
    major_engine.running = req.enabled
    return {"running": major_engine.running}


@app.post("/api/major/pause/{strategy}")
async def pause_major_strategy(strategy: str, req: ToggleRequest) -> dict[str, Any]:
    if strategy not in major_engine.strategy_paused:
        raise HTTPException(status_code=404, detail="Unknown major strategy")
    major_engine.strategy_paused[strategy] = req.enabled
    return {"strategy": strategy, "paused": major_engine.strategy_paused[strategy]}


@app.post("/api/major/reset")
async def reset_major_arena() -> dict[str, Any]:
    res = major_engine.reset_arena()
    if is_sync_configured():
        await asyncio.to_thread(backup_db_to_github, MAJOR_DB_PATH, MAJOR_REMOTE_STATE)
    return res


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "running": engine.running, "cycle_count": engine.cycle_count}


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    return engine.get_snapshot()


@app.post("/api/poll")
async def force_poll() -> dict[str, Any]:
    return await engine.run_cycle()


@app.post("/api/engine/running")
async def set_running(req: ToggleRequest) -> dict[str, Any]:
    engine.running = req.enabled
    return {"running": engine.running}


@app.post("/api/kill-switch")
async def set_kill_switch(req: ToggleRequest, close_all: bool = False) -> dict[str, Any]:
    engine.global_kill_switch = req.enabled
    closed = 0
    if req.enabled and close_all:
        closed = engine.close_all_positions()
    return {"global_kill_switch": engine.global_kill_switch, "positions_closed": closed}


@app.post("/api/reset")
async def reset_arena() -> dict[str, Any]:
    res = engine.reset_arena()
    if is_sync_configured():
        await asyncio.to_thread(backup_db_to_github, CONFIG.db_path)
    return res


@app.post("/api/strategy/{strategy}/pause")
async def pause_strategy(strategy: str, req: ToggleRequest) -> dict[str, Any]:
    if strategy not in engine.strategy_paused:
        raise HTTPException(status_code=404, detail="Unknown strategy")
    engine.strategy_paused[strategy] = req.enabled
    return {"strategy": strategy, "paused": engine.strategy_paused[strategy]}


@app.post("/api/test-injection")
async def test_injection(req: InjectionTestRequest) -> dict[str, Any]:
    res = sanitize_untrusted_text(req.text)
    return {
        "blocked": res.is_blocked,
        "injection_score": res.injection_score,
        "threat_flags": res.threat_flags,
        "invisible_char_count": res.invisible_char_count,
        "clean_text": res.clean_text,
        "verdict": "BLOCKED BY SHIELD" if res.is_blocked else "ALLOWED (still clamped by numeric guardrails)",
    }


@app.post("/api/wallets")
async def add_wallet(req: WalletAddRequest) -> dict[str, Any]:
    wallets = engine.smart_strategy.load_wallets()
    addr = req.address.strip()
    if any(w["address"] == addr for w in wallets):
        raise HTTPException(status_code=409, detail="Wallet already tracked")
    wallets.append(
        {
            "address": addr,
            "label": req.label.strip(),
            "weight": req.weight,
            "enabled": True,
            "notes": "Added via dashboard",
        }
    )
    engine.smart_strategy.save_wallets(wallets)
    return {"wallets": wallets}


@app.post("/api/wallets/{address}/toggle")
async def toggle_wallet(address: str, req: ToggleRequest) -> dict[str, Any]:
    wallets = engine.smart_strategy.load_wallets()
    found = False
    for w in wallets:
        if w["address"] == address:
            w["enabled"] = req.enabled
            found = True
    if not found:
        raise HTTPException(status_code=404, detail="Wallet not found")
    engine.smart_strategy.save_wallets(wallets)
    return {"wallets": wallets}


@app.delete("/api/wallets/{address}")
async def remove_wallet(address: str) -> dict[str, Any]:
    wallets = [w for w in engine.smart_strategy.load_wallets() if w["address"] != address]
    engine.smart_strategy.save_wallets(wallets)
    return {"wallets": wallets}
