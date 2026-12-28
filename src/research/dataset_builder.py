"""Multi-Regime 1h OHLCV Dataset Builder for MemeArena Self-Improvement Lab.

Pulls **180 days** (~4,320 completed 1h candles per asset) of real market data
across multiple Bull / Chop / Bear regimes using FREE, keyless public endpoints:
  - Binance Vision (`data-api.binance.vision/api/v3/klines`) — HTTP 200, quote USDT vol
  - OKX Public (`www.okx.com/api/v5/market/history-candles`) — Tier-1/2 Solana memes
  - Optional GeckoTerminal v2 (`before_timestamp`, `include_empty_intervals=true`)

Every file is stored under `data/ohlcv_1h_history/{symbol}.json` with format:
  {"symbol": str, "source": str, "bars": [[ts_sec, o, h, l, c, usd_vol], ...]}
All bars are completed (in-progress current hour is dropped) and timestamps are Unix seconds.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

HISTORY_DIR = Path("data/ohlcv_1h_history")
HEADERS = {"User-Agent": "MemeArenaResearch/2.0", "Accept": "application/json"}

# Solana ecosystem majors + liquid memes on Binance Vision (0 geo-block, quote USDT vol)
BINANCE_SYMBOLS: list[tuple[str, str]] = [
    ("SOL", "SOLUSDT"),
    ("BONK", "BONKUSDT"),
    ("WIF", "WIFUSDT"),
    ("BOME", "BOMEUSDT"),
    ("PENGU", "PENGUUSDT"),
    ("TRUMP", "TRUMPUSDT"),
    ("JUP", "JUPUSDT"),
    ("RAY", "RAYUSDT"),
    ("ORCA", "ORCAUSDT"),
    ("ACT", "ACTUSDT"),
    ("AIXBT", "AIXBTUSDT"),
    ("PYTH", "PYTHUSDT"),
    ("JTO", "JTOUSDT"),
    ("PNUT", "PNUTUSDT"),
    ("MEME", "MEMEUSDT"),
    ("FLOKI", "FLOKIUSDT"),
    ("PEPE", "PEPEUSDT"),
    ("DOGE", "DOGEUSDT"),
    ("WLD", "WLDUSDT"),
    ("SUI", "SUIUSDT"),
]

# Solana memes missing from Binance Vision spot, available on OKX public API
OKX_INSTRUMENTS: list[tuple[str, str]] = [
    ("MEW", "MEW-USDT"),
    ("GOAT", "GOAT-USDT"),
    ("MOODENG", "MOODENG-USDT"),
    ("POPCAT", "POPCAT-USDT-SWAP"),
    ("FARTCOIN", "FARTCOIN-USDT-SWAP"),
    ("PIPPIN", "PIPPIN-USDT-SWAP"),
    ("SPX", "SPX-USDT-SWAP"),
]


def _drop_forming_bar(bars: list[list[float]], now_s: float | None = None) -> list[list[float]]:
    if not bars:
        return bars
    now = time.time() if now_s is None else now_s
    if (now - float(bars[-1][0])) < 3600.0:
        return bars[:-1]
    return bars


def fetch_binance_vision_1h(
    client: httpx.Client,
    symbol: str,
    days: int = 180,
) -> list[list[float]]:
    target = days * 24
    rows: dict[int, list[float]] = {}
    end_ms = int(time.time() * 1000)
    while len(rows) < target:
        r = client.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": symbol, "interval": "1h", "limit": 1000, "endTime": end_ms},
        )
        if r.status_code != 200:
            break
        batch = r.json()
        if not isinstance(batch, list) or not batch:
            break
        for k in batch:
            ts = int(k[0] // 1000)
            rows[ts] = [ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7])]
        oldest_ms = int(batch[0][0])
        if len(batch) < 1000 or oldest_ms >= end_ms:
            break
        end_ms = oldest_ms - 1
        time.sleep(0.08)
    out = [rows[t] for t in sorted(rows)]
    return _drop_forming_bar(out)


def fetch_okx_1h(
    client: httpx.Client,
    inst_id: str,
    days: int = 180,
) -> list[list[float]]:
    target = days * 24
    rows: dict[int, list[float]] = {}
    after_ms: int | None = None
    max_pages = (target // 100) + 4
    for _ in range(max_pages):
        params: dict[str, Any] = {"instId": inst_id, "bar": "1H", "limit": 100}
        if after_ms is not None:
            params["after"] = str(after_ms)
        r = client.get("https://www.okx.com/api/v5/market/history-candles", params=params)
        if r.status_code != 200:
            break
        payload = r.json()
        batch = payload.get("data") or []
        if not batch:
            break
        for k in batch:
            # OKX row: [ts_ms, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
            ts = int(int(k[0]) // 1000)
            vol_usd = float(k[7]) if len(k) > 7 and k[7] else float(k[5]) * float(k[4])
            rows[ts] = [ts, float(k[1]), float(k[2]), float(k[3]), float(k[4]), vol_usd]
        oldest_ms = int(batch[-1][0])  # OKX returns newest -> oldest
        if len(rows) >= target or len(batch) < 100 or (after_ms is not None and oldest_ms >= after_ms):
            break
        after_ms = oldest_ms
        time.sleep(0.11)
    out = [rows[t] for t in sorted(rows)]
    return _drop_forming_bar(out)


def build_dataset(days: int = 180, force: bool = False) -> dict[str, Any]:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"assets": [], "total_bars": 0}
    with httpx.Client(timeout=15.0, headers=HEADERS, follow_redirects=True) as client:
        for label, pair in BINANCE_SYMBOLS:
            out_path = HISTORY_DIR / f"{label}.json"
            if out_path.exists() and not force:
                data = json.loads(out_path.read_text(encoding="utf-8"))
                n = len(data.get("bars") or [])
                summary["assets"].append((label, "binance", n))
                summary["total_bars"] += n
                continue
            try:
                bars = fetch_binance_vision_1h(client, pair, days=days)
                if len(bars) >= 200:
                    out_path.write_text(
                        json.dumps({"symbol": label, "source": f"binance:{pair}", "bars": bars}),
                        encoding="utf-8",
                    )
                    summary["assets"].append((label, "binance", len(bars)))
                    summary["total_bars"] += len(bars)
                    print(f"  [OK] {label:10s} (binance:{pair:12s}) {len(bars):5d} bars ({len(bars)/24:.1f}d)")
                else:
                    print(f"  [SKIP] {label:10s} only {len(bars)} bars")
            except Exception as exc:
                print(f"  [ERR] {label:10s}: {exc}")

        for label, inst in OKX_INSTRUMENTS:
            out_path = HISTORY_DIR / f"{label}.json"
            if out_path.exists() and not force:
                data = json.loads(out_path.read_text(encoding="utf-8"))
                n = len(data.get("bars") or [])
                summary["assets"].append((label, "okx", n))
                summary["total_bars"] += n
                continue
            try:
                bars = fetch_okx_1h(client, inst, days=days)
                if len(bars) >= 200:
                    out_path.write_text(
                        json.dumps({"symbol": label, "source": f"okx:{inst}", "bars": bars}),
                        encoding="utf-8",
                    )
                    summary["assets"].append((label, "okx", len(bars)))
                    summary["total_bars"] += len(bars)
                    print(f"  [OK] {label:10s} (okx:{inst:18s}) {len(bars):5d} bars ({len(bars)/24:.1f}d)")
                else:
                    print(f"  [SKIP] {label:10s} only {len(bars)} bars")
            except Exception as exc:
                print(f"  [ERR] {label:10s}: {exc}")

    return summary


if __name__ == "__main__":
    t0 = time.time()
    print("Building 180-day multi-regime 1h OHLCV dataset...")
    res = build_dataset(days=180)
    print(
        f"Done in {time.time() - t0:.1f}s — {len(res['assets'])} assets, "
        f"{res['total_bars']:,} total completed 1h bars."
    )
