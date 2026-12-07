from __future__ import annotations

import base64
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app as backend  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def encrypt_bundle(plaintext_obj: dict[str, Any], password: str) -> dict[str, Any]:
    """Encrypt JSON payload using PBKDF2-HMAC-SHA256 + AES-256-GCM (WebCrypto compatible)."""
    raw_bytes = json.dumps(plaintext_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    salt = os.urandom(16)
    iv = os.urandom(12)

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=100_000,
    )
    key = kdf.derive(password.encode("utf-8"))
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(iv, raw_bytes, None)

    return {
        "v": 1,
        "iter": 100_000,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "data": base64.b64encode(ciphertext).decode("ascii"),
    }


def main() -> None:
    password = os.environ.get("DASHBOARD_PASSWORD", "").strip()
    if not password:
        raise RuntimeError(
            "DASHBOARD_PASSWORD 未设置！请在 .env 或 GitHub Repo Secrets 中配置 DASHBOARD_PASSWORD。"
        )

    logger.info("Fetching full Bursa Malaysia universe...")
    universe = backend.get_bursa_universe(force=True)
    active_syms = [
        item["symbol"]
        for item in universe
        if item["symbol"] == "^KLSE" or item.get("klse_vol", 0) > 0
    ]
    logger.info("Active Bursa instruments to scan: %d (universe: %d)", len(active_syms), len(universe))

    # Pre-warm macro news cache
    news_ctx = backend.get_market_news_context(force=True)
    logger.info("Macro news loaded: %s (%s), %d headlines", news_ctx["macro_label"], news_ctx["macro_score_100"], news_ctx["headline_count"])

    results_map: dict[str, dict[str, Any]] = {}
    errors = 0
    with ThreadPoolExecutor(max_workers=10) as executor:
        future_map = {executor.submit(backend._process_symbol, sym, True): sym for sym in active_syms}
        for fut in as_completed(future_map):
            sym = future_map[fut]
            try:
                results_map[sym] = fut.result()
            except Exception:
                errors += 1

    all_results = sorted(results_map.values(), key=lambda x: x["potential_score"], reverse=True)
    logger.info("Scan finished: %d valid stocks, %d skipped.", len(all_results), errors)

    # Populate backend._scan_state so journal helpers can read latest prices
    with backend._scan_lock:
        backend._scan_state["results"] = results_map
        backend._scan_state["scanned"] = len(active_syms)
        backend._scan_state["total"] = len(active_syms)
        backend._scan_state["universe_total"] = len(universe)
        backend._scan_state["is_running"] = False

    liquid_indiv = [
        s
        for s in all_results
        if not s["symbol"].startswith("^") and s["price"] >= 0.25 and s.get("avg_vol_20", 0) >= 80000
    ]
    if len(liquid_indiv) < 30:
        liquid_indiv = [
            s for s in all_results if not s["symbol"].startswith("^") and s["price"] >= 0.10
        ]

    # Pre-select top 35 bullish & top 20 bearish candidates, then fetch company-specific news & re-score
    pre_bull = sorted(
        [s for s in liquid_indiv if 2 <= s["signals"]["predicted_up_days"] <= 7],
        key=lambda x: x["signals"]["bullish_rank_score"],
        reverse=True,
    )[:35]
    pre_bear = sorted(
        liquid_indiv,
        key=lambda x: x["signals"]["bearish_rank_score"],
        reverse=True,
    )[:20]
    candidate_syms = list({s["symbol"] for s in (pre_bull + pre_bear)})
    logger.info("Fetching company-specific news for %d top candidates...", len(candidate_syms))

    def _rescore_with_specific_news(sym: str) -> dict[str, Any]:
        raw = backend._fetch_raw_stock(sym, force_refresh=False)
        news_info = backend.get_stock_news_sentiment(sym, raw["name"], raw["sector"], fetch_specific=True)
        forecast = backend.run_forecast_model(
            raw["_close_series"],
            sym,
            news_sentiment=float(news_info["score"]),
        )
        score = backend.compute_potential_score(raw, forecast)
        return backend._build_summary_item(raw, forecast, score, news_info)

    with ThreadPoolExecutor(max_workers=10) as executor:
        futs = {executor.submit(_rescore_with_specific_news, sym): sym for sym in candidate_syms}
        for fut in as_completed(futs):
            try:
                updated = fut.result()
                results_map[updated["symbol"]] = updated
            except Exception:
                pass

    all_results = sorted(results_map.values(), key=lambda x: x["potential_score"], reverse=True)
    with backend._scan_lock:
        backend._scan_state["results"] = results_map

    liquid_indiv = [
        s
        for s in all_results
        if not s["symbol"].startswith("^") and s["price"] >= 0.25 and s.get("avg_vol_20", 0) >= 80000
    ]
    if len(liquid_indiv) < 20:
        liquid_indiv = [s for s in all_results if not s["symbol"].startswith("^") and s["price"] >= 0.10]

    bullish_candidates = [
        s
        for s in liquid_indiv
        if 2 <= s["signals"]["predicted_up_days"] <= 7
        and s["signals"]["expected_return_7d"] > 0
        and s["rsi_14"] <= 72
        and (s.get("news_sentiment") or {}).get("score", 0.0) >= -0.05
    ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [
            s
            for s in liquid_indiv
            if 2 <= s["signals"]["predicted_up_days"] <= 7 and s["signals"]["expected_return_7d"] > 0
        ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [s for s in liquid_indiv if 2 <= s["signals"]["predicted_up_days"] <= 7]

    top_bullish = sorted(bullish_candidates, key=lambda x: x["signals"]["bullish_rank_score"], reverse=True)[:10]
    top_bearish = sorted(liquid_indiv, key=lambda x: x["signals"]["bearish_rank_score"], reverse=True)[:10]

    # Run autonomous daily 1-share buy & auto-sell evaluation
    if top_bullish:
        backend._auto_record_daily_if_empty(top_bullish)
        bearish_syms = {s["symbol"] for s in top_bearish}
        backend._auto_evaluate_and_sell(bearish_syms)

    # Build journal snapshot using backend endpoint logic
    with backend.app.test_request_context("/api/journal"):
        journal_resp = backend.get_journal()
        journal_data = journal_resp.get_json()

    # Build chart details for ^KLSE + Top 10 Bullish + Top 10 Bearish + Journal symbols + Top 120 scored stocks
    detail_symbols: list[str] = []
    seen_det = set()
    priority_syms = (
        ["^KLSE"]
        + [s["symbol"] for s in top_bullish]
        + [s["symbol"] for s in top_bearish]
        + [r["symbol"] for r in (journal_data.get("records") or [])]
        + [s["symbol"] for s in all_results[:120]]
    )
    for sym in priority_syms:
        if sym not in seen_det:
            seen_det.add(sym)
            detail_symbols.append(sym)

    specific_news_set = {"^KLSE"} | {s["symbol"] for s in top_bullish} | {s["symbol"] for s in top_bearish}
    details: dict[str, Any] = {}
    for sym in detail_symbols:
        try:
            raw = backend._fetch_raw_stock(sym, force_refresh=False)
            fetch_spec = sym in specific_news_set
            news_info = backend.get_stock_news_sentiment(sym, raw["name"], raw["sector"], fetch_specific=fetch_spec)
            forecast = backend.run_forecast_model(
                raw["_close_series"],
                sym,
                horizon_days=30,
                news_sentiment=float(news_info["score"]),
            )
            details[sym] = {
                "stock": results_map.get(sym),
                "news": news_info,
                "history": raw["history"],
                "forecast": forecast,
            }
        except Exception as exc:
            logger.warning("Detail build failed for %s: %s", sym, exc)

    bundle = {
        "generated_at_myt": datetime.now(backend.MYT).strftime("%Y-%m-%d %H:%M:%S MYT"),
        "market": backend.get_bursa_market_status(),
        "scan_progress": {
            "is_running": False,
            "scanned": len(active_syms),
            "total": len(active_syms),
            "universe_total": len(universe),
            "valid_count": len(all_results),
        },
        "news_summary": {
            "macro_score_100": news_ctx["macro_score_100"],
            "macro_label": news_ctx["macro_label"],
            "headline_count": news_ctx["headline_count"],
            "updated_at_myt": news_ctx["updated_at_myt"],
            "headlines": news_ctx["headlines"][:6],
        },
        "stocks": all_results,
        "top_bullish": top_bullish,
        "top_bearish": top_bearish,
        "journal": journal_data,
        "details": details,
    }

    encrypted = encrypt_bundle(bundle, password)
    out_dir = os.path.join(ROOT_DIR, "docs", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "bundle.enc.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(encrypted, f, ensure_ascii=False)

    size_kb = os.path.getsize(out_path) / 1024.0
    logger.info("Encrypted static bundle written to %s (%.1f KB, %d stock details).", out_path, size_kb, len(details))


if __name__ == "__main__":
    main()
