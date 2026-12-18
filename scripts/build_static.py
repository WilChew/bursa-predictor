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


def _update_ai_accuracy_ledger(
    results_map: dict[str, dict[str, Any]],
    tracked_syms: set[str],
    is_premarket: bool,
    custom_deep: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lock pre-market AI predictions (Top 10 Bull/Bear + custom lists) and settle after 17:00 MYT close."""
    ledger_path = os.path.join(ROOT_DIR, "ai_accuracy_ledger.json")
    ledger: dict[str, Any] = {
        "global_stats": {"total": 0, "correct": 0, "wrong": 0, "pending": 0, "accuracy_pct": 0.0},
        "archived_summary": {"correct": 0, "wrong": 0},
        "daily": {},
    }
    if os.path.exists(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                ledger.update(loaded)
        except Exception as exc:
            logger.warning("Failed to load ai_accuracy_ledger.json: %s", exc)

    daily = ledger.setdefault("daily", {})
    archived = ledger.setdefault("archived_summary", {"correct": 0, "wrong": 0})
    now_myt = datetime.now(backend.MYT)
    today_str = now_myt.strftime("%Y-%m-%d")
    is_after_close = (now_myt.weekday() < 5 and now_myt.hour >= 17) or (now_myt.weekday() >= 5)

    # Record pre-market AI predictions ONLY before 09:00 MYT open (no intraday/post-close creation)
    if is_premarket and tracked_syms:
        day_entry = daily.setdefault(today_str, {"settled": False, "correct": 0, "wrong": 0, "predictions": {}})
        preds = day_entry.setdefault("predictions", {})
        for sym in tracked_syms:
            item = results_map.get(sym)
            if not item:
                continue
            sig = item.get("signals") or {}
            if sym not in preds:
                preds[sym] = {
                    "ai_dir": str(sig.get("today_dir", "UP")),
                    "today_prob_up": float(sig.get("today_prob_up", 50.0)),
                    "today_exp_ret": float(sig.get("today_exp_ret", 0.0)),
                    "ai_action": str(sig.get("ai_action", "HOLD")),
                    "prob_up_7d": float(sig.get("prob_up_7d", 50.0)),
                    "expected_return_7d": float(sig.get("expected_return_7d", 0.0)),
                    "predicted_up_days": int(sig.get("predicted_up_days", 4)),
                    "actual_chg_pct": float(item.get("change_pct", 0.0)),
                    "status": "PENDING",
                }
            else:
                preds[sym]["actual_chg_pct"] = float(item.get("change_pct", 0.0))

    if now_myt.weekday() < 5 and 7 <= now_myt.hour and not is_after_close and custom_deep:
        day_entry = daily.setdefault(today_str, {"settled": False, "correct": 0, "wrong": 0, "predictions": {}})
        preds = day_entry.setdefault("predictions", {})
        c_deep_map = day_entry.setdefault("custom_deep", {})
        for sym, d_val in custom_deep.items():
            if sym not in c_deep_map:
                c_deep_map[sym] = d_val
            # Ensure every custom stock is also tracked in daily predictions so none are skipped
            if sym not in preds and sym in results_map:
                item = results_map[sym]
                sig = item.get("signals") or {}
                preds[sym] = {
                    "ai_dir": str(d_val.get("today_dir", sig.get("today_dir", "UP"))),
                    "today_prob_up": float(d_val.get("today_prob_up", sig.get("today_prob_up", 50.0))),
                    "today_exp_ret": float(d_val.get("today_exp_ret", sig.get("today_exp_ret", 0.0))),
                    "ai_action": str(sig.get("ai_action", "HOLD")),
                    "prob_up_7d": float(sig.get("prob_up_7d", 50.0)),
                    "expected_return_7d": float(sig.get("expected_return_7d", 0.0)),
                    "predicted_up_days": int(d_val.get("sustain_days", sig.get("predicted_up_days", 4))),
                    "actual_chg_pct": float(item.get("change_pct", 0.0)),
                    "status": "PENDING",
                }

    # Settle previous days or today after 17:00 MYT close
    for d_str in sorted(daily.keys()):
        day_entry = daily[d_str]
        preds = day_entry.get("predictions") or {}
        should_settle = (d_str < today_str) or (d_str == today_str and is_after_close)
        c_cnt = 0
        w_cnt = 0
        for sym, rec in preds.items():
            if d_str == today_str and sym in results_map:
                rec["actual_chg_pct"] = float(results_map[sym].get("change_pct", 0.0))
            if should_settle:
                chg = float(rec.get("actual_chg_pct", 0.0))
                if abs(chg) < 0.01:
                    rec["status"] = "FLAT"
                else:
                    is_ok = (rec.get("ai_dir") == "UP" and chg > 0.0) or (rec.get("ai_dir") == "DOWN" and chg < 0.0)
                    rec["status"] = "CORRECT" if is_ok else "WRONG"
                    if is_ok:
                        c_cnt += 1
                    else:
                        w_cnt += 1
            else:
                rec["status"] = "PENDING"
        if should_settle:
            day_entry["settled"] = True
            day_entry["correct"] = c_cnt
            day_entry["wrong"] = w_cnt

    # Archive days older than the most recent 14 days
    sorted_days = sorted(daily.keys())
    while len(sorted_days) > 14:
        old_day = sorted_days.pop(0)
        old_entry = daily.pop(old_day)
        archived["correct"] = int(archived.get("correct", 0)) + int(old_entry.get("correct", 0))
        archived["wrong"] = int(archived.get("wrong", 0)) + int(old_entry.get("wrong", 0))

    total_c = int(archived.get("correct", 0))
    total_w = int(archived.get("wrong", 0))
    pending_cnt = 0
    for day_entry in daily.values():
        if day_entry.get("settled"):
            total_c += int(day_entry.get("correct", 0))
            total_w += int(day_entry.get("wrong", 0))
        else:
            pending_cnt += len(day_entry.get("predictions") or {})

    total_settled = total_c + total_w
    ledger["global_stats"] = {
        "total": total_settled,
        "correct": total_c,
        "wrong": total_w,
        "pending": pending_cnt,
        "accuracy_pct": round((total_c / total_settled) * 100.0, 1) if total_settled > 0 else 0.0,
    }

    try:
        with open(ledger_path, "w", encoding="utf-8") as f:
            json.dump(ledger, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning("Failed to save ai_accuracy_ledger.json: %s", exc)
    return ledger


def main() -> None:
    password = os.environ.get("DASHBOARD_PASSWORD", "").strip()
    if not password:
        raise RuntimeError(
            "DASHBOARD_PASSWORD 未设置！请在 .env 或 GitHub Repo Secrets 中配置 DASHBOARD_PASSWORD。"
        )

    cal_state = backend.auto_calibrate_prediction_params()
    cal_fb = backend.build_ai_calibration_feedback()

    logger.info("Fetching full Bursa Malaysia universe...")
    universe = backend.get_bursa_universe(force=True)

    # Always scan all user custom watchlist symbols & open journal symbols even if today's intraday volume is 0
    must_scan_syms: set[str] = set()
    for cw_path in [os.path.join(ROOT_DIR, "custom_watchlist.json")]:
        if os.path.exists(cw_path):
            try:
                for x in json.load(open(cw_path, "r", encoding="utf-8")):
                    raw_s = x.get("symbol", "") if isinstance(x, dict) else str(x)
                    if str(raw_s).strip():
                        must_scan_syms.add(backend.normalize_symbol(str(raw_s)))
            except Exception:
                pass
    cw_dir = os.path.join(ROOT_DIR, "custom_lists")
    if os.path.isdir(cw_dir):
        for fname in sorted(os.listdir(cw_dir)):
            if fname.endswith(".json"):
                try:
                    for x in json.load(open(os.path.join(cw_dir, fname), "r", encoding="utf-8")):
                        raw_s = x.get("symbol", "") if isinstance(x, dict) else str(x)
                        if str(raw_s).strip():
                            must_scan_syms.add(backend.normalize_symbol(str(raw_s)))
                except Exception:
                    pass
    journal_path = os.path.join(ROOT_DIR, "trade_journal.json")
    if os.path.exists(journal_path):
        try:
            for r in json.load(open(journal_path, "r", encoding="utf-8")):
                if isinstance(r, dict) and r.get("symbol") and r.get("status") == "HOLDING":
                    must_scan_syms.add(backend.normalize_symbol(str(r["symbol"])))
        except Exception:
            pass

    active_syms = [
        item["symbol"]
        for item in universe
        if item["symbol"] == "^KLSE" or item.get("klse_vol", 0) > 0 or item["symbol"] in must_scan_syms
    ]
    for sym in sorted(must_scan_syms):
        if sym and sym not in active_syms:
            active_syms.append(sym)
    logger.info("Active Bursa instruments to scan: %d (universe: %d, forced custom/holding: %d)", len(active_syms), len(universe), len(must_scan_syms))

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
    for s in all_results:
        sig = s.get("signals") or {}
        if "today_dir" not in sig:
            p1 = float(sig.get("prob_up_1d", 50.0))
            sig["today_dir"] = "UP" if p1 >= 50.0 else "DOWN"
            sig["today_prob_up"] = p1
            sig["today_exp_ret"] = float(sig.get("expected_return_1d", 0.0))
            sig["today_ai"] = False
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

    # Load persistent custom watchlists (custom_watchlist.json + per-user custom_lists/*.json)
    custom_watchlist_path = os.path.join(ROOT_DIR, "custom_watchlist.json")
    custom_lists_dir = os.path.join(ROOT_DIR, "custom_lists")
    custom_syms: list[str] = []
    custom_entries: list[dict[str, Any]] = []

    def _collect_custom_file(fpath: str, record_entries: bool) -> None:
        if not os.path.exists(fpath):
            return
        try:
            with open(fpath, "r", encoding="utf-8") as cw_file:
                loaded_cw = json.load(cw_file)
            if not isinstance(loaded_cw, list):
                return
            for item in loaded_cw:
                if isinstance(item, dict):
                    sym_norm = backend.normalize_symbol(str(item.get("symbol", "")))
                    if sym_norm and sym_norm in results_map:
                        if sym_norm not in custom_syms:
                            custom_syms.append(sym_norm)
                        if record_entries:
                            custom_entries.append({
                                "symbol": sym_norm,
                                "buy_price": float(item["buy_price"]) if item.get("buy_price") not in (None, "") else float(results_map[sym_norm]["price"]),
                                "buy_date": str(item.get("buy_date") or datetime.now(backend.MYT).strftime("%Y-%m-%d")),
                                "shares": max(1, int(float(item.get("shares") or 100))),
                                "updated_at": str(item.get("updated_at") or ""),
                            })
                elif str(item).strip():
                    sym_norm = backend.normalize_symbol(str(item))
                    if sym_norm in results_map:
                        if sym_norm not in custom_syms:
                            custom_syms.append(sym_norm)
                        if record_entries:
                            custom_entries.append({
                                "symbol": sym_norm,
                                "buy_price": float(results_map[sym_norm]["price"]),
                                "buy_date": datetime.now(backend.MYT).strftime("%Y-%m-%d"),
                                "shares": 100,
                                "updated_at": "",
                            })
        except Exception as exc:
            logger.warning("Failed to load %s: %s", fpath, exc)

    _collect_custom_file(custom_watchlist_path, record_entries=True)
    if os.path.isdir(custom_lists_dir):
        for fname in sorted(os.listdir(custom_lists_dir)):
            if fname.endswith(".json"):
                _collect_custom_file(os.path.join(custom_lists_dir, fname), record_entries=False)

    # Pre-select top 35 bullish, top 20 bearish, top 25 most liquid blue-chips, plus user's custom watchlist
    pre_bull = sorted(
        [s for s in liquid_indiv if 1 <= s["signals"]["predicted_up_days"] <= 7],
        key=lambda x: x["signals"]["bullish_rank_score"],
        reverse=True,
    )[:35]
    pre_bear = sorted(
        liquid_indiv,
        key=lambda x: x["signals"]["bearish_rank_score"],
        reverse=True,
    )[:20]
    pre_liquid = sorted(
        liquid_indiv,
        key=lambda x: float(x.get("price", 0.0)) * float(x.get("avg_vol_20", 0.0)),
        reverse=True,
    )[:25]
    candidate_syms = list({s["symbol"] for s in (pre_bull + pre_bear + pre_liquid)} | set(custom_syms))
    logger.info("Fetching company-specific news for %d candidates (incl. %d custom)...", len(candidate_syms), len(custom_syms))

    # Fetch ^KLSE benchmark first for relative strength (Alpha) & market regime
    klse_ret_20d = 0.0
    klse_above_ma20 = True
    try:
        klse_raw = backend._fetch_raw_stock("^KLSE", force_refresh=True)
        klse_ret_20d = float(klse_raw.get("ret_20d", 0.0))
        klse_ma20 = klse_raw.get("_ma20")
        if klse_ma20:
            klse_above_ma20 = float(klse_raw["price"]) >= float(klse_ma20)
    except Exception as exc:
        logger.warning("KLSE benchmark check failed: %s", exc)

    is_defensive_regime = (not klse_above_ma20) and (news_ctx["macro_score_100"] < -25.0)
    market_regime = {
        "label": "偏弱防御模式" if is_defensive_regime else ("震荡中性" if not klse_above_ma20 else "趋势偏多"),
        "is_defensive": is_defensive_regime,
        "klse_ret_20d": round(klse_ret_20d, 2),
        "klse_above_ma20": klse_above_ma20,
    }
    logger.info("Market regime: %s (KLSE 20d: %.2f%%)", market_regime["label"], klse_ret_20d)

    # Step 1: Fetch company-specific news for top candidates in parallel
    candidate_news_map: dict[str, dict[str, Any]] = {}

    def _fetch_cand_news(sym: str) -> tuple[str, dict[str, Any]]:
        raw = backend._fetch_raw_stock(sym, force_refresh=False)
        n_info = backend.get_stock_news_sentiment(sym, raw["name"], raw["sector"], fetch_specific=True)
        existing = results_map.get(sym, {})
        ex_sig = existing.get("signals", {})
        quant_ctx = {
            "price": existing.get("price", raw.get("price")),
            "change_pct": existing.get("change_pct", raw.get("change_pct", 0.0)),
            "volume_ratio": existing.get("volume_ratio", raw.get("volume_ratio", 1.0)),
            "ret_5d": round(float(raw.get("ret_5d", 0.0)), 2),
            "ret_20d": round(float(raw.get("ret_20d", 0.0)), 2),
            "rsi_14": existing.get("rsi_14", 50.0),
            "prob_up_7d": ex_sig.get("prob_up_7d", 50.0),
            "exp_ret_7d": ex_sig.get("expected_return_7d", 0.0),
            "bt_win_rate": ex_sig.get("bt_win_rate", 50.0),
            "predicted_up_days": ex_sig.get("predicted_up_days", 4),
        }
        return sym, {
            "name": raw["name"],
            "news_info": n_info,
            "headlines": n_info.get("headlines", []),
            "quant": quant_ctx,
        }

    with ThreadPoolExecutor(max_workers=10) as executor:
        for fut in as_completed({executor.submit(_fetch_cand_news, sym): sym for sym in candidate_syms}):
            try:
                sym, info_obj = fut.result()
                candidate_news_map[sym] = info_obj
            except Exception:
                pass

    # Step 2: AI runs pre-market (< 09:00 MYT) OR once in the morning (< 12:00 MYT) if today has no locked predictions yet
    now_myt = datetime.now(backend.MYT)
    today_str = now_myt.strftime("%Y-%m-%d")
    ledger_path = os.path.join(ROOT_DIR, "ai_accuracy_ledger.json")
    today_preds: dict[str, Any] = {}
    today_custom_deep: dict[str, Any] = {}
    if os.path.exists(ledger_path):
        try:
            with open(ledger_path, "r", encoding="utf-8") as lf:
                l_data = json.load(lf)
            day_obj = (l_data.get("daily") or {}).get(today_str) or {}
            today_preds = day_obj.get("predictions") or {}
            today_custom_deep = day_obj.get("custom_deep") or {}
        except Exception as exc:
            logger.warning("Failed to load morning AI predictions: %s", exc)

    is_premarket = (now_myt.weekday() < 5 and 7 <= now_myt.hour < 9) or (
        now_myt.weekday() < 5 and 7 <= now_myt.hour < 17 and len(today_preds) == 0
    )
    need_custom_deep = bool(custom_syms) and (
        is_premarket or (now_myt.weekday() < 5 and 7 <= now_myt.hour < 17 and any(s not in today_custom_deep for s in custom_syms))
    )
    ai_scores: dict[str, dict[str, Any]] = {}
    if is_premarket:
        ai_scores = backend.batch_analyze_news_with_gemini(candidate_news_map, calibration_feedback=cal_fb)
    else:
        logger.info("Non-premarket run (%s MYT): skipping Gemini AI call and reusing morning ledger (%d locked).", now_myt.strftime("%H:%M"), len(today_preds))
        for sym, p_rec in today_preds.items():
            ai_scores[sym] = {
                "action": p_rec.get("ai_action", "HOLD"),
                "prob_up_7d": p_rec.get("prob_up_7d", 50.0),
                "expected_return_7d": p_rec.get("expected_return_7d", 0.0),
                "predicted_up_days": p_rec.get("predicted_up_days", 4),
                "today_dir": p_rec.get("ai_dir", "UP"),
                "today_prob_up": p_rec.get("today_prob_up", 50.0),
                "today_exp_ret": p_rec.get("today_exp_ret", 0.0),
                "score": 0.0,
                "reason": "",
            }

    # Deep news-driven analysis specifically for user custom watchlist stocks (including sustained days)
    if need_custom_deep:
        custom_cand_map = {sym: candidate_news_map[sym] for sym in custom_syms if sym in candidate_news_map}
        fresh_deep = backend.deep_analyze_custom_stocks_with_gemini(custom_cand_map, news_ctx, calibration_feedback=cal_fb)
        for sym, d_val in fresh_deep.items():
            today_custom_deep[sym] = d_val

    for sym, info_obj in candidate_news_map.items():
        try:
            raw = backend._fetch_raw_stock(sym, force_refresh=False)
            news_info = dict(info_obj["news_info"])
            if sym in ai_scores:
                ai = ai_scores[sym]
                # Blend 75% Gemini AI stock assessment + 25% macro Bursa sentiment
                blended = 0.75 * float(ai["score"]) + 0.25 * float(news_ctx["macro_score"])
                blended_100 = round(blended * 100.0, 1)
                news_info["score"] = round(blended, 3)
                news_info["score_100"] = blended_100
                news_info["label"] = "利好" if blended > 0.08 else ("利空" if blended < -0.08 else "中性")
                news_info["ai_powered"] = True
                news_info["ai_reason"] = ai.get("reason", "")

            forecast = backend.run_forecast_model(
                raw["_close_series"],
                sym,
                news_sentiment=float(news_info["score"]),
            )
            score = backend.compute_potential_score(raw, forecast)
            item = backend._build_summary_item(raw, forecast, score, news_info, klse_ret_20d=klse_ret_20d)
            if sym in ai_scores:
                ai = ai_scores[sym]
                ai_act = str(ai.get("action", "HOLD"))
                old_p7 = float(item["signals"]["prob_up_7d"])
                new_p7 = round(max(5.0, min(92.0, float(ai.get("prob_up_7d", old_p7)))), 1)
                new_ret = round(float(ai.get("expected_return_7d", item["signals"]["expected_return_7d"])), 2)
                new_days = max(1, min(7, int(ai.get("predicted_up_days", item["signals"]["predicted_up_days"]))))
                item["signals"]["prob_up_7d"] = new_p7
                item["signals"]["prob_down_7d"] = round(100.0 - new_p7, 1)
                item["signals"]["expected_return_7d"] = new_ret
                item["signals"]["predicted_up_days"] = new_days
                if new_ret > 0:
                    gain_pct = round(max(2.0, new_ret), 2)
                    item["signals"]["target_gain_pct"] = gain_pct
                    item["signals"]["target_sell_price"] = round(float(item["price"]) * (1.0 + gain_pct / 100.0), 3)
                item["signals"]["sell_timing"] = (
                    f"AI 建议持有 {new_days} 个交易日，"
                    f"目标 {item['signals']['target_sell_price']:.3f} (+{item['signals']['target_gain_pct']}%) 自动止盈"
                )
                item["signals"]["ai_action"] = ai_act
                item["signals"]["today_dir"] = str(ai.get("today_dir", "UP"))
                item["signals"]["today_prob_up"] = float(ai.get("today_prob_up", item["signals"].get("prob_up_1d", 50.0)))
                item["signals"]["today_exp_ret"] = float(ai.get("today_exp_ret", item["signals"].get("expected_return_1d", 0.0)))
                item["signals"]["today_ai"] = True
                if sym in today_custom_deep:
                    cd = today_custom_deep[sym]
                    item["signals"]["today_dir"] = str(cd.get("today_dir", item["signals"]["today_dir"]))
                    item["signals"]["today_prob_up"] = float(cd.get("today_prob_up", item["signals"]["today_prob_up"]))
                    item["signals"]["today_exp_ret"] = float(cd.get("today_exp_ret", item["signals"]["today_exp_ret"]))
                    item["signals"]["sustain_dir"] = cd.get("sustain_dir", "涨")
                    item["signals"]["sustain_days"] = int(cd.get("sustain_days", 3))
                    item["signals"]["sustain_exp_ret"] = float(cd.get("sustain_exp_ret", 0.0))
                    item["signals"]["custom_action"] = cd.get("action", "继续持有")
                    item["signals"]["deep_summary"] = cd.get("deep_summary", "")
                prob_delta = new_p7 - old_p7
                act_bull_delta = 15.0 if ai_act == "BUY" else (-25.0 if ai_act == "SELL" else 0.0)
                act_bear_delta = 18.0 if ai_act == "SELL" else (-15.0 if ai_act == "BUY" else 0.0)
                intraday_penalty = -8.0 if float(item.get("change_pct", 0.0)) < 0.0 else 0.0
                item["signals"]["bullish_rank_score"] = round(
                    float(item["signals"]["bullish_rank_score"]) + prob_delta * 0.5 + act_bull_delta + intraday_penalty, 2
                )
                item["signals"]["bearish_rank_score"] = round(
                    float(item["signals"]["bearish_rank_score"]) - prob_delta * 0.5 + act_bear_delta, 2
                )
            results_map[sym] = item
        except Exception:
            pass

    all_results = sorted(results_map.values(), key=lambda x: x["potential_score"], reverse=True)
    for s in all_results:
        sig = s.get("signals") or {}
        if "today_dir" not in sig:
            p1 = float(sig.get("prob_up_1d", 50.0))
            sig["today_dir"] = "UP" if p1 >= 50.0 else "DOWN"
            sig["today_prob_up"] = p1
            sig["today_exp_ret"] = float(sig.get("expected_return_1d", 0.0))
            sig["today_ai"] = False
    with backend._scan_lock:
        backend._scan_state["results"] = results_map

    liquid_indiv = [
        s
        for s in all_results
        if not s["symbol"].startswith("^") and s["price"] >= 0.25 and s.get("avg_vol_20", 0) >= 80000
    ]
    if len(liquid_indiv) < 20:
        liquid_indiv = [s for s in all_results if not s["symbol"].startswith("^") and s["price"] >= 0.10]

    min_bt_win = 53.0 if is_defensive_regime else 48.0
    bullish_candidates = [
        s
        for s in liquid_indiv
        if 1 <= s["signals"]["predicted_up_days"] <= 7
        and s["signals"]["expected_return_7d"] > 0
        and s.get("change_pct", 0.0) >= 0.0
        and s["rsi_14"] <= 72
        and s["signals"].get("bias_ma20", 0.0) <= 15.0
        and not (s["volume_ratio"] > 2.0 and s["signals"].get("upper_wick_ratio", 0.0) > 0.60)
        and s["signals"].get("bt_win_rate", 50.0) >= min_bt_win
        and s["signals"].get("ai_action", "HOLD") != "SELL"
        and s["signals"].get("today_dir", "UP") == "UP"
        and (s.get("news_sentiment") or {}).get("score", 0.0) >= -0.05
    ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [
            s
            for s in liquid_indiv
            if 1 <= s["signals"]["predicted_up_days"] <= 7
            and s["signals"]["expected_return_7d"] > 0
            and s.get("change_pct", 0.0) >= -0.5
            and s["signals"].get("bias_ma20", 0.0) <= 18.0
            and s["signals"].get("ai_action", "HOLD") != "SELL"
            and (s.get("news_sentiment") or {}).get("score", 0.0) >= -0.05
        ]
    if len(bullish_candidates) < 10:
        bullish_candidates = [
            s
            for s in liquid_indiv
            if 1 <= s["signals"]["predicted_up_days"] <= 7
            and s["signals"].get("ai_action", "HOLD") != "SELL"
        ]

    # Prioritize stocks explicitly judged BUY by AI, then sort by bullish_rank_score
    ranked_bull = sorted(
        bullish_candidates,
        key=lambda x: (1 if x["signals"].get("ai_action") == "BUY" else 0, x["signals"]["bullish_rank_score"]),
        reverse=True,
    )

    # Sector diversification: max 2 stocks per sector in Top 10 Buyable
    top_bullish: list[dict[str, Any]] = []
    sector_counts: dict[str, int] = {}
    overflow: list[dict[str, Any]] = []
    for s in ranked_bull:
        sec = s.get("sector", "其他")
        cnt = sector_counts.get(sec, 0)
        if cnt < 2 and len(top_bullish) < 10:
            top_bullish.append(s)
            sector_counts[sec] = cnt + 1
        else:
            overflow.append(s)
    for s in overflow:
        if len(top_bullish) >= 10:
            break
        top_bullish.append(s)

    top_bearish = sorted(liquid_indiv, key=lambda x: x["signals"]["bearish_rank_score"], reverse=True)[:10]

    # Settle matured positions first, then record today's AI-filtered picks
    if top_bullish:
        bearish_syms = {s["symbol"] for s in top_bearish}
        backend._auto_evaluate_and_sell(bearish_syms)
        backend._auto_record_daily_if_empty(top_bullish, is_defensive=bool(market_regime.get("is_defensive", False)))

    # Build journal snapshot using backend endpoint logic
    with backend.app.test_request_context("/api/journal"):
        journal_resp = backend.get_journal()
        journal_data = journal_resp.get_json()

    # Ensure every custom stock has a deep-analysis record (quant/news fallback if AI unavailable)
    for sym in custom_syms:
        if sym not in today_custom_deep and sym in results_map:
            it = results_map[sym]
            sg = it.get("signals") or {}
            ns = it.get("news_sentiment") or {}
            t_dir = str(sg.get("today_dir", "UP"))
            s_dir = "涨" if t_dir == "UP" else "跌"
            s_days = max(1, min(7, int(sg.get("predicted_up_days", 3))))
            raw_ret = float(sg.get("expected_return_7d", 0.0))
            s_ret = round(max(1.0, abs(raw_ret)) if s_dir == "涨" else -max(1.0, abs(raw_ret)), 2)
            today_custom_deep[sym] = {
                "today_dir": t_dir,
                "today_prob_up": float(sg.get("today_prob_up", 50.0)),
                "today_exp_ret": float(sg.get("today_exp_ret", 0.0)),
                "sustain_dir": s_dir,
                "sustain_days": s_days,
                "sustain_exp_ret": s_ret,
                "action": "继续持有" if s_dir == "涨" else "观望",
                "deep_summary": f"马股宏观{news_ctx.get('macro_label', '中性')}，个股新闻{ns.get('label', '中性')}，量化模型预计{s_dir}势维持约{s_days}个交易日。",
            }

    # Update global & per-stock pre-market AI accuracy ledger ONLY for Top 10 Bull/Bear + custom lists
    tracked_syms = {s["symbol"] for s in top_bullish} | {s["symbol"] for s in top_bearish} | set(custom_syms)
    ai_accuracy_data = _update_ai_accuracy_ledger(results_map, tracked_syms, is_premarket, custom_deep=today_custom_deep)

    # Build chart details for ^KLSE + Top 10 Bullish + Top 10 Bearish + Journal symbols + Top 120 scored stocks
    detail_symbols: list[str] = []
    seen_det = set()
    priority_syms = (
        ["^KLSE"]
        + custom_syms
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
            # Reuse Gemini-refined news_info if already computed for this symbol
            if sym in results_map and isinstance(results_map[sym].get("news_sentiment"), dict) and results_map[sym]["news_sentiment"].get("headlines"):
                news_info = results_map[sym]["news_sentiment"]
            else:
                fetch_spec = sym in specific_news_set
                news_info = backend.get_stock_news_sentiment(sym, raw["name"], raw["sector"], fetch_specific=fetch_spec)
            forecast = backend.run_forecast_model(
                raw["_close_series"],
                sym,
                horizon_days=30,
                news_sentiment=float(news_info["score"]),
            )
            if sym in results_map and isinstance(forecast.get("horizons"), dict) and "7" in forecast["horizons"]:
                sig = results_map[sym]["signals"]
                forecast["horizons"]["7"]["prob_up"] = sig["prob_up_7d"]
                forecast["horizons"]["7"]["prob_down"] = sig["prob_down_7d"]
                forecast["horizons"]["7"]["expected_return_pct"] = sig["expected_return_7d"]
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
        "market_regime": market_regime,
        "model_calibration": cal_state,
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
        "custom_watchlist": custom_entries,
        "custom_deep": today_custom_deep,
        "ai_accuracy": ai_accuracy_data,
        "gh_sync_token": os.environ.get("GH_SYNC_PAT", "").strip(),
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
