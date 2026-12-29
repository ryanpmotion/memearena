from __future__ import annotations

import base64
import gzip
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

import httpx

STATE_FILE_PATH = "paper_trading.db.gz"
STATE_BRANCH = "state"


def _github_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "MemeArena-StateSync/1.0",
    }


def is_sync_configured() -> bool:
    return bool(
        os.getenv("GITHUB_STATE_TOKEN", "").strip()
        and os.getenv("STATE_REPO", "").strip()
    )


def restore_db_from_github(db_path: Path, remote_path: str = STATE_FILE_PATH) -> bool:
    """Restore SQLite DB from the private `state` branch of STATE_REPO on startup.

    Prevents Render's ephemeral free-tier disk from resetting portfolios back to $100
    after a container restart or redeploy.
    """
    token = os.getenv("GITHUB_STATE_TOKEN", "").strip()
    repo = os.getenv("STATE_REPO", "").strip()
    if not token or not repo:
        return False

    url = f"https://api.github.com/repos/{repo}/contents/{remote_path}"
    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.get(url, headers=_github_headers(token), params={"ref": STATE_BRANCH})
            if r.status_code == 404:
                print("[state_sync] No remote state snapshot yet; starting fresh.")
                return False
            r.raise_for_status()
            payload = r.json()
            raw_b64 = payload.get("content", "")
            if not raw_b64:
                # Large files use download_url
                dl_url = payload.get("download_url")
                if not dl_url:
                    return False
                dl = client.get(dl_url, headers=_github_headers(token))
                dl.raise_for_status()
                gz_bytes = dl.content
            else:
                gz_bytes = base64.b64decode(raw_b64)

            db_bytes = gzip.decompress(gz_bytes)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = db_path.with_suffix(".restore.tmp")
            tmp.write_bytes(db_bytes)
            # Sanity-check SQLite integrity before replacing live DB
            with sqlite3.connect(tmp) as conn:
                res = conn.execute("PRAGMA integrity_check").fetchone()
                if not res or res[0] != "ok":
                    raise RuntimeError(f"SQLite integrity check failed: {res}")
            tmp.replace(db_path)
            print(f"[state_sync] Restored {len(db_bytes):,} bytes from {repo}@{STATE_BRANCH}")
            return True
    except Exception as exc:
        print(f"[state_sync] Restore skipped/failed: {exc}")
        return False


def _ensure_state_branch(client: httpx.Client, repo: str, token: str) -> None:
    headers = _github_headers(token)
    r = client.get(f"https://api.github.com/repos/{repo}/git/ref/heads/{STATE_BRANCH}", headers=headers)
    if r.status_code == 200:
        return
    # Create orphan-ish branch starting from default branch SHA
    repo_info = client.get(f"https://api.github.com/repos/{repo}", headers=headers)
    repo_info.raise_for_status()
    default_branch = repo_info.json().get("default_branch", "main")
    ref_r = client.get(
        f"https://api.github.com/repos/{repo}/git/ref/heads/{default_branch}",
        headers=headers,
    )
    ref_r.raise_for_status()
    sha = ref_r.json()["object"]["sha"]
    create_r = client.post(
        f"https://api.github.com/repos/{repo}/git/refs",
        headers=headers,
        json={"ref": f"refs/heads/{STATE_BRANCH}", "sha": sha},
    )
    if create_r.status_code not in (200, 201, 422):
        create_r.raise_for_status()


def backup_db_to_github(db_path: Path, remote_path: str = STATE_FILE_PATH) -> bool:
    """Safely snapshot SQLite DB and push gzipped bytes to the `state` branch."""
    token = os.getenv("GITHUB_STATE_TOKEN", "").strip()
    repo = os.getenv("STATE_REPO", "").strip()
    if not token or not repo or not db_path.exists():
        return False

    headers = _github_headers(token)
    with tempfile.TemporaryDirectory() as tmpdir:
        snap_path = Path(tmpdir) / "snapshot.db"
        try:
            # Safe consistent online backup even while SQLite is active
            with sqlite3.connect(db_path) as src, sqlite3.connect(snap_path) as dst:
                src.backup(dst)
        except Exception:
            shutil.copy2(db_path, snap_path)

        gz_bytes = gzip.compress(snap_path.read_bytes(), compresslevel=6)
        b64_content = base64.b64encode(gz_bytes).decode("ascii")

    try:
        with httpx.Client(timeout=25.0) as client:
            _ensure_state_branch(client, repo, token)
            url = f"https://api.github.com/repos/{repo}/contents/{remote_path}"
            existing_sha = None
            get_r = client.get(url, headers=headers, params={"ref": STATE_BRANCH})
            if get_r.status_code == 200:
                existing_sha = get_r.json().get("sha")

            body: dict[str, str] = {
                "message": f"chore(state): snapshot {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
                "content": b64_content,
                "branch": STATE_BRANCH,
            }
            if existing_sha:
                body["sha"] = existing_sha

            put_r = client.put(url, headers=headers, json=body)
            put_r.raise_for_status()
            print(f"[state_sync] Backed up {len(gz_bytes):,} gz bytes to {repo}@{STATE_BRANCH}")
            return True
    except Exception as exc:
        print(f"[state_sync] Backup failed: {exc}")
        return False
