"""Algorithms from the Cube Cam Supabase project (table ``public.algorithms``).

Set ``CUBECAM_SUPABASE_URL`` and ``CUBECAM_SUPABASE_KEY`` (the project's publishable key) in
the environment or in ``backend/.env``.  Each fetch is copied to ``data/algs_cache.json`` so the
app keeps working offline with the last algorithms it saw.  Sets the table doesn't have come
from the JSON files in ``algs/data``.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
CACHE = Path(__file__).resolve().parents[2] / "data" / "algs_cache.json"
TIMEOUT = 5.0


def setting(name: str) -> str | None:
    """A setting from the environment, else from ``backend/.env``; None when empty."""
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                if k.strip() == name:
                    return v.strip().strip('"').strip("'") or None
    return None


def _settings() -> tuple[str, str] | None:
    url, key = setting("CUBECAM_SUPABASE_URL"), setting("CUBECAM_SUPABASE_KEY")
    return (url.rstrip("/"), key) if url and key else None


PAGE = 1000  # Supabase's REST API returns at most this many rows per request


def _fetch(url: str, key: str) -> list[dict]:
    rows: list[dict] = []
    while True:
        req = urllib.request.Request(
            f"{url}/rest/v1/algorithms?select=alg_set,case_id,name,case_group,alg,preferred,slot,sort,source"
            f"&order=alg_set,sort,id&limit={PAGE}&offset={len(rows)}",
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            page = json.loads(r.read().decode("utf-8"))
        rows += page
        if len(page) < PAGE:
            return rows


def to_sets(rows: list[dict]) -> dict[str, dict]:
    """Table rows -> {set: {"set", "cases": [...]}} in the same shape as the JSON files."""
    sets: dict[str, dict] = {}
    for r in rows:
        s = sets.setdefault(r["alg_set"], {"set": r["alg_set"], "cases": [], "_by_id": {}})
        c = s["_by_id"].get(r["case_id"])
        if c is None:
            c = {"id": r["case_id"], "name": r["name"], "group": r.get("case_group") or "", "algs": [], "preferred": None,
                 "source": r.get("source") or "supabase"}
            if r.get("slot"):
                c["slot"] = r["slot"]
            s["_by_id"][r["case_id"]] = c
            s["cases"].append(c)
        if r.get("preferred") and c["preferred"] is None:
            c["preferred"] = len(c["algs"])
        c["algs"].append(r["alg"])
    for s in sets.values():
        s.pop("_by_id")
        for c in s["cases"]:
            c["preferred"] = c["preferred"] or 0
    return sets


def load() -> tuple[dict[str, dict], str]:
    """({set: raw set}, where it came from).  Empty when Supabase isn't set up and there's no cache."""
    if os.environ.get("CUBECAM_ALGS") == "files":  # tests: the files only, no network
        return {}, "files"
    cfg = _settings()
    if cfg:
        try:
            rows = _fetch(*cfg)
            if rows:
                CACHE.parent.mkdir(parents=True, exist_ok=True)
                CACHE.write_text(json.dumps(rows), encoding="utf-8")
                return to_sets(rows), "supabase"
        except Exception:  # offline, or the project is paused: use the last copy
            pass
    if CACHE.exists():
        try:
            return to_sets(json.loads(CACHE.read_text(encoding="utf-8"))), "cache"
        except ValueError:
            pass
    return {}, "files"
