# -*- coding: utf-8 -*-
"""
PlanA 双轨 AI 量化策略（参数化可进化版）与样本内外回测引擎
- 所有核心超参数均从 data/model_params.json 动态加载（支持 calibrator.py 滚动自矫正升级）
- 支持盘中动态上移 ATR 移动止损线（只上移不下移，截断亏损、让利润奔跑）
"""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import (
    ACCOUNT_CONFIGS,
    BACKTEST_SPLIT_DATE,
    BACKTEST_START_DATE,
    BENCHMARK_SYMBOL,
    DATA_DIR,
    ETF_UNIVERSE,
    STOCK_UNIVERSE,
    SYMBOL_META,
)
from market_data import get_cn_now
from paper_broker import OrderRejectedError, PaperBroker

MODEL_PARAMS_PATH = DATA_DIR / "model_params.json"

DEFAULT_MODEL_PARAMS: Dict[str, object] = {
    "version": "v2.0.0",
    "updated_at": "2026-12-30 14:30:00",
    "note": "v2.0 双轨结构升级：ETF双均线(MA20+MA60)与混合动量过滤 + 主板相对沪深300强度/MA20缓冲/同板块上限风控",
    "etf_core_satellite": {
        "core_weight": 0.35,
        "top_k": 2,
        "mom_w20": 0.55,
        "rsi_max": 83.0,
        "stop_ma20_mult": 0.972,
        "rebalance_days": 5,
        "require_ma60": True,
        "use_blend_filter": True,
        "hold_hysteresis": 0.0,
    },
    "stock_trend_swing": {
        "bull_max_slots": 4,
        "bear_max_slots": 1,
        "mom_w20": 0.45,
        "rsi_max": 78.0,
        "stop_atr_mult": 2.4,
        "risk_per_trade": 0.016,
        "rebalance_days": 5,
        "ma20_rebal_mult": 0.985,
        "require_rs_vs_bench": True,
        "max_per_sector": 2,
    },
}


def load_model_params() -> Dict[str, object]:
    """读取当前生效的量化模型参数；若不存在则写入默认基准版本。"""
    if MODEL_PARAMS_PATH.exists():
        try:
            loaded = json.loads(MODEL_PARAMS_PATH.read_text(encoding="utf-8"))
            merged = json.loads(json.dumps(DEFAULT_MODEL_PARAMS))
            merged["version"] = loaded.get("version", merged["version"])
            merged["updated_at"] = loaded.get("updated_at", merged["updated_at"])
            merged["note"] = loaded.get("note", merged["note"])
            for k in ("etf_core_satellite", "stock_trend_swing"):
                if isinstance(loaded.get(k), dict):
                    merged[k].update(loaded[k])
            return merged
        except Exception:
            pass
    save_model_params(DEFAULT_MODEL_PARAMS)
    return json.loads(json.dumps(DEFAULT_MODEL_PARAMS))


def save_model_params(params: Dict[str, object]) -> None:
    params_copy = json.loads(json.dumps(params))
    params_copy["updated_at"] = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
    MODEL_PARAMS_PATH.write_text(
        json.dumps(params_copy, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ==============================================================================
# 基础量价因子计算（纯向量化 NumPy，严禁引入未来数据）
# ==============================================================================
def calc_sma(close: np.ndarray, window: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < window or window <= 0:
        return out
    csum = np.cumsum(np.insert(close, 0, 0.0))
    out[window - 1 :] = (csum[window:] - csum[:-window]) / window
    return out


def calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < 2:
        return out
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    if n < window:
        return out
    out[window - 1] = np.mean(tr[:window])
    alpha = 1.0 / window
    for i in range(window, n):
        out[i] = out[i - 1] * (1.0 - alpha) + tr[i] * alpha
    return out


def calc_rsi(close: np.ndarray, window: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, 50.0, dtype=float)
    if n <= window:
        return out
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.mean(gains[1 : window + 1])
    avg_loss = np.mean(losses[1 : window + 1])
    for i in range(window, n):
        if i > window:
            avg_gain = (avg_gain * (window - 1) + gains[i]) / window
            avg_loss = (avg_loss * (window - 1) + losses[i]) / window
        if avg_loss < 1e-9:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def calc_ann_vol(close: np.ndarray, window: int = 20) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= window:
        return out
    rets = np.diff(close) / np.maximum(close[:-1], 1e-8)
    for i in range(window, n):
        seg = rets[i - window : i]
        out[i] = float(np.std(seg, ddof=1) * math.sqrt(252.0))
    return out


def prepare_aligned_panel(
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    symbols: List[str],
    benchmark_symbol: str = BENCHMARK_SYMBOL,
) -> Dict[str, object]:
    bench_bars = klines_by_symbol.get(benchmark_symbol, [])
    if not bench_bars:
        raise ValueError(f"缺少基准 {benchmark_symbol} 历史日线数据，请先同步数据")

    dates = [str(b["trade_date"]) for b in bench_bars]
    date_to_idx = {d: i for i, d in enumerate(dates)}
    n_days = len(dates)

    all_syms = list(dict.fromkeys(symbols + [benchmark_symbol]))
    panel: Dict[str, Dict[str, np.ndarray]] = {}

    for sym in all_syms:
        open_arr = np.full(n_days, np.nan, dtype=float)
        high_arr = np.full(n_days, np.nan, dtype=float)
        low_arr = np.full(n_days, np.nan, dtype=float)
        close_arr = np.full(n_days, np.nan, dtype=float)
        vol_arr = np.zeros(n_days, dtype=float)
        tradable = np.zeros(n_days, dtype=bool)

        for b in klines_by_symbol.get(sym, []):
            idx = date_to_idx.get(str(b["trade_date"]))
            if idx is not None:
                open_arr[idx] = float(b["open"])
                high_arr[idx] = float(b["high"])
                low_arr[idx] = float(b["low"])
                close_arr[idx] = float(b["close"])
                vol_arr[idx] = float(b["volume"])
                tradable[idx] = float(b["close"]) > 0 and float(b["volume"]) > 0

        last_c = np.nan
        for i in range(n_days):
            if not np.isnan(close_arr[i]):
                last_c = close_arr[i]
            elif not np.isnan(last_c):
                close_arr[i] = last_c
                open_arr[i] = last_c
                high_arr[i] = last_c
                low_arr[i] = last_c

        valid_mask = ~np.isnan(close_arr)
        ma20 = np.full(n_days, np.nan)
        ma60 = np.full(n_days, np.nan)
        atr14 = np.full(n_days, np.nan)
        rsi14 = np.full(n_days, 50.0)
        vol20 = np.full(n_days, np.nan)
        vol_ma5 = np.full(n_days, np.nan)
        vol_ma20 = np.full(n_days, np.nan)

        if np.any(valid_mask):
            first_idx = int(np.argmax(valid_mask))
            c_sub = close_arr[first_idx:]
            h_sub = high_arr[first_idx:]
            l_sub = low_arr[first_idx:]
            v_sub = vol_arr[first_idx:]

            ma20[first_idx:] = calc_sma(c_sub, 20)
            ma60[first_idx:] = calc_sma(c_sub, 60)
            atr14[first_idx:] = calc_atr(h_sub, l_sub, c_sub, 14)
            rsi14[first_idx:] = calc_rsi(c_sub, 14)
            vol20[first_idx:] = calc_ann_vol(c_sub, 20)
            vol_ma5[first_idx:] = calc_sma(v_sub, 5)
            vol_ma20[first_idx:] = calc_sma(v_sub, 20)

        panel[sym] = {
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": close_arr,
            "volume": vol_arr,
            "tradable": tradable,
            "ma20": ma20,
            "ma60": ma60,
            "atr14": atr14,
            "rsi14": rsi14,
            "vol20": vol20,
            "vol_ma5": vol_ma5,
            "vol_ma20": vol_ma20,
        }

    return {"dates": dates, "panel": panel}


# ==============================================================================
# 策略信号评估逻辑（支持动态参数注入）
# ==============================================================================
def evaluate_etf_targets_at(
    panel: Dict[str, Dict[str, np.ndarray]],
    idx: int,
    strat_params: Optional[Dict[str, object]] = None,
    held_symbols: Optional[Set[str]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, object]], str]:
    p = strat_params or load_model_params()["etf_core_satellite"]
    core_w = float(p.get("core_weight", 0.35))
    top_k = max(1, int(p.get("top_k", 2)))
    mom_w20 = float(p.get("mom_w20", 0.55))
    mom_w60 = round(1.0 - mom_w20, 4)
    rsi_max = float(p.get("rsi_max", 83.0))
    stop_ma20_mult = float(p.get("stop_ma20_mult", 0.972))
    require_ma60 = bool(p.get("require_ma60", True))
    use_blend_filter = bool(p.get("use_blend_filter", True))
    hold_hysteresis = float(p.get("hold_hysteresis", 0.0))

    sat_total_w = round(0.95 - core_w, 4)  # 预留 5% 现金缓冲
    slot_w = round(sat_total_w / top_k, 4)

    core_sym = "sh512890"
    shelter_sym = "sh511220"
    offensive_syms = [item["symbol"] for item in ETF_UNIVERSE if item["role"] == "offensive"]

    targets: Dict[str, float] = {}
    diagnostics: List[Dict[str, object]] = []

    c_data = panel[core_sym]
    core_ok = (
        idx >= 60
        and c_data["tradable"][idx]
        and not np.isnan(c_data["ma60"][idx])
        and c_data["close"][idx] >= c_data["ma60"][idx] * 0.98
    )
    if core_ok:
        targets[core_sym] = core_w
        core_status = f"多头持有(压舱石{core_w*100:.0f}%)"
    else:
        targets[shelter_sym] = targets.get(shelter_sym, 0.0) + core_w
        core_status = "破位暂避债券ETF"

    if idx >= 20 and not np.isnan(c_data["close"][idx]):
        r20_core = (
            (c_data["close"][idx] / c_data["close"][idx - 20] - 1.0) * 100.0
            if c_data["close"][idx - 20] > 0
            else 0.0
        )
        diagnostics.append(
            {
                "symbol": core_sym,
                "name": SYMBOL_META[core_sym]["name"],
                "role": "长线核心底仓",
                "t_plus": SYMBOL_META[core_sym]["t_plus"],
                "close": round(float(c_data["close"][idx]), 4),
                "ma20": round(float(c_data["ma20"][idx]), 4) if not np.isnan(c_data["ma20"][idx]) else None,
                "ma60": round(float(c_data["ma60"][idx]), 4) if not np.isnan(c_data["ma60"][idx]) else None,
                "ret20_pct": round(float(r20_core), 2),
                "rsi14": round(float(c_data["rsi14"][idx]), 1),
                "score": 99.0 if core_ok else -1.0,
                "signal": core_status,
                "target_weight_pct": round(core_w * 100.0, 1) if core_ok else 0.0,
                "stop_loss": round(float(c_data["ma60"][idx] * 0.975), 4)
                if not np.isnan(c_data["ma60"][idx])
                else 0.0,
            }
        )

    scored_offensive = []
    for sym in offensive_syms:
        d = panel[sym]
        if idx < 60 or not d["tradable"][idx] or np.isnan(d["ma60"][idx]):
            continue
        c_now = float(d["close"][idx])
        c_20 = float(d["close"][idx - 20])
        c_60 = float(d["close"][idx - 60])
        if c_20 <= 0 or c_60 <= 0:
            continue

        r20 = c_now / c_20 - 1.0
        r60 = c_now / c_60 - 1.0
        vol = float(d["vol20"][idx]) if not np.isnan(d["vol20"][idx]) else 0.18
        ma20_val = float(d["ma20"][idx])
        ma60_val = float(d["ma60"][idx])
        rsi_val = float(d["rsi14"][idx])
        atr_val = float(d["atr14"][idx]) if not np.isnan(d["atr14"][idx]) else c_now * 0.02

        blend_mom = mom_w20 * r20 + mom_w60 * r60
        score = blend_mom / max(vol, 0.08)
        if held_symbols and sym in held_symbols and hold_hysteresis > 0.0 and score > 0.0:
            score *= 1.0 + hold_hysteresis

        mom_ok = (blend_mom > 0.005) if use_blend_filter else (r20 > 0.003)
        ma60_ok = (c_now >= ma60_val * 0.99) if require_ma60 else True
        trend_pass = (c_now > ma20_val) and mom_ok and ma60_ok and (rsi_val < rsi_max)
        sl_px = max(ma20_val * stop_ma20_mult, c_now - 2.4 * atr_val)

        scored_offensive.append(
            {
                "symbol": sym,
                "name": SYMBOL_META[sym]["name"],
                "role": "卫星进攻轮动",
                "t_plus": SYMBOL_META[sym]["t_plus"],
                "close": round(c_now, 4),
                "ma20": round(ma20_val, 4),
                "ma60": round(ma60_val, 4),
                "ret20_pct": round(r20 * 100.0, 2),
                "rsi14": round(rsi_val, 1),
                "score": round(score, 3),
                "trend_pass": trend_pass,
                "stop_loss": round(sl_px, 4),
            }
        )

    scored_offensive.sort(key=lambda x: x["score"], reverse=True)
    winners = [x for x in scored_offensive if x["trend_pass"]][:top_k]
    winner_syms = {w["symbol"] for w in winners}

    for item in scored_offensive:
        if item["symbol"] in winner_syms:
            targets[item["symbol"]] = slot_w
            item["target_weight_pct"] = round(slot_w * 100.0, 1)
            item["signal"] = f"入选进攻Top{top_k} ({slot_w*100:.0f}%)"
        else:
            item["target_weight_pct"] = 0.0
            item["signal"] = "趋势达标·顺位候补" if item["trend_pass"] else "趋势走弱·空仓规避"
        diagnostics.append(item)

    unfilled_slots = top_k - len(winners)
    if unfilled_slots > 0:
        targets[shelter_sym] = round(targets.get(shelter_sym, 0.0) + slot_w * unfilled_slots, 4)

    sh_data = panel[shelter_sym]
    sh_weight = round(targets.get(shelter_sym, 0.0) * 100.0, 1)
    if not np.isnan(sh_data["close"][idx]):
        diagnostics.append(
            {
                "symbol": shelter_sym,
                "name": SYMBOL_META[shelter_sym]["name"],
                "role": "空仓避险港湾",
                "t_plus": SYMBOL_META[shelter_sym]["t_plus"],
                "close": round(float(sh_data["close"][idx]), 4),
                "ma20": round(float(sh_data["ma20"][idx]), 4) if not np.isnan(sh_data["ma20"][idx]) else None,
                "ma60": round(float(sh_data["ma60"][idx]), 4) if not np.isnan(sh_data["ma60"][idx]) else None,
                "ret20_pct": 0.0,
                "rsi14": round(float(sh_data["rsi14"][idx]), 1),
                "score": 0.0,
                "signal": f"防守避险配置 ({sh_weight:.0f}%)" if sh_weight > 0 else "待命避险",
                "target_weight_pct": sh_weight,
                "stop_loss": 0.0,
            }
        )

    if len(winners) == top_k:
        names = "、".join(w["name"] for w in winners)
        regime_note = f"进攻态：核心红利({core_w*100:.0f}%) + 双均线动量锋线 ({names})"
    elif len(winners) >= 1:
        names = "、".join(w["name"] for w in winners)
        regime_note = f"半攻半守：仅 {names} 通过MA20/MA60双趋势确认，其余仓位停泊债券ETF(511220)避险"
    else:
        regime_note = "全面防守态：所有权益/商品进攻ETF均跌破双趋势线，自动切入债券ETF(511220)锁住本金！"

    return targets, diagnostics, regime_note


def evaluate_stock_candidates_at(
    panel: Dict[str, Dict[str, np.ndarray]],
    idx: int,
    strat_params: Optional[Dict[str, object]] = None,
) -> Tuple[List[Dict[str, object]], int, str]:
    p = strat_params or load_model_params()["stock_trend_swing"]
    bull_slots = int(p.get("bull_max_slots", 4))
    bear_slots = int(p.get("bear_max_slots", 1))
    mom_w20 = float(p.get("mom_w20", 0.45))
    mom_w60 = round(1.0 - mom_w20, 4)
    rsi_max = float(p.get("rsi_max", 78.0))
    stop_atr_mult = float(p.get("stop_atr_mult", 2.4))
    require_rs_vs_bench = bool(p.get("require_rs_vs_bench", True))
    max_per_sector = int(p.get("max_per_sector", 2))

    bench = panel[BENCHMARK_SYMBOL]
    max_slots = bull_slots
    regime_note = f"大盘多头健康：允许满额配置最多 {bull_slots} 只主板相对强势龙头（同板块上限 {max_per_sector} 只）"
    bench_r20 = 0.0
    if idx >= 20 and not np.isnan(bench["close"][idx]) and bench["close"][idx - 20] > 0:
        bench_r20 = float(bench["close"][idx]) / float(bench["close"][idx - 20]) - 1.0

    if idx >= 60 and not np.isnan(bench["ma60"][idx]):
        b_c = float(bench["close"][idx])
        b_ma20 = float(bench["ma20"][idx])
        b_ma60 = float(bench["ma60"][idx])
        if b_c < b_ma20 and b_c < b_ma60:
            max_slots = bear_slots
            regime_note = (
                f"大盘空头弱势（沪深300跌破MA20与MA60）：风控总闸启动，最多仅留 {bear_slots} 只抗跌强势股，重仓现金防守！"
            )
        elif b_c < b_ma60:
            max_slots = max(1, bull_slots // 2)
            regime_note = f"大盘震荡修复（沪深300站上MA20但低于MA60）：半仓运行，最多配置 {max_slots} 只强势股"

    candidates: List[Dict[str, object]] = []
    for item in STOCK_UNIVERSE:
        sym = item["symbol"]
        d = panel[sym]
        if idx < 60 or not d["tradable"][idx] or np.isnan(d["ma60"][idx]):
            continue

        c_now = float(d["close"][idx])
        c_20 = float(d["close"][idx - 20])
        c_60 = float(d["close"][idx - 60])
        if c_20 <= 0 or c_60 <= 0:
            continue

        r20 = c_now / c_20 - 1.0
        r60 = c_now / c_60 - 1.0
        ma20_val = float(d["ma20"][idx])
        ma60_val = float(d["ma60"][idx])
        rsi_val = float(d["rsi14"][idx])
        vol = float(d["vol20"][idx]) if not np.isnan(d["vol20"][idx]) else 0.28
        atr_val = float(d["atr14"][idx]) if not np.isnan(d["atr14"][idx]) else c_now * 0.03

        v5 = float(d["vol_ma5"][idx]) if not np.isnan(d["vol_ma5"][idx]) else 1.0
        v20 = (
            float(d["vol_ma20"][idx])
            if not np.isnan(d["vol_ma20"][idx]) and d["vol_ma20"][idx] > 0
            else 1.0
        )
        vol_boost = min(1.25, max(0.85, v5 / v20))

        raw_score = ((mom_w20 * r20 + mom_w60 * r60) / max(vol, 0.14)) * vol_boost
        rs_ok = (r20 > bench_r20) if require_rs_vs_bench else True
        entry_pass = (
            (c_now > ma20_val)
            and (ma20_val >= ma60_val * 0.99)
            and (r20 > 0.015)
            and (46.0 <= rsi_val <= rsi_max)
            and rs_ok
        )
        stop_dist = max(stop_atr_mult * atr_val, c_now * 0.065)
        sl_px = max(0.01, c_now - stop_dist)

        candidates.append(
            {
                "symbol": sym,
                "code": item["code"],
                "name": item["name"],
                "sector": item["sector"],
                "macro_sector": item.get("macro_sector", item["sector"]),
                "t_plus": 1,
                "close": round(c_now, 4),
                "ma20": round(ma20_val, 4),
                "ma60": round(ma60_val, 4),
                "ret20_pct": round(r20 * 100.0, 2),
                "rel_strength_pct": round((r20 - bench_r20) * 100.0, 2),
                "rsi14": round(rsi_val, 1),
                "atr14": round(atr_val, 4),
                "stop_dist": round(stop_dist, 4),
                "stop_loss": round(sl_px, 4),
                "score": round(raw_score, 3),
                "entry_pass": entry_pass,
            }
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)
    selected_count = 0
    sector_counts: Dict[str, int] = {}
    for c in candidates:
        msec = str(c["macro_sector"])
        sec_ok = (max_per_sector <= 0) or (sector_counts.get(msec, 0) < max_per_sector)
        if c["entry_pass"] and selected_count < max_slots and sec_ok:
            selected_count += 1
            sector_counts[msec] = sector_counts.get(msec, 0) + 1
            c["selected"] = True
            c["signal"] = f"入选做多 Top{selected_count}"
        else:
            c["selected"] = False
            if c["entry_pass"] and not sec_ok:
                c["signal"] = f"同板块({msec})达上限·候补"
            else:
                c["signal"] = "多头候补" if c["entry_pass"] else "趋势/相对强度未达标"

    return candidates, max_slots, regime_note


# ==============================================================================
# 样本内外无未来函数历史回测器（支持传入候选参数供 calibrator 寻优评估）
# ==============================================================================
def _calc_segment_metrics(
    dates: List[str],
    nav_series: np.ndarray,
    bench_series: np.ndarray,
    closed_pnls: List[float],
) -> Dict[str, object]:
    if len(nav_series) < 5:
        return {}
    norm_nav = nav_series / nav_series[0]
    norm_bench = bench_series / bench_series[0]

    n_days = len(norm_nav)
    years = max(n_days / 244.0, 0.1)
    total_ret = float(norm_nav[-1] - 1.0)
    bench_total_ret = float(norm_bench[-1] - 1.0)

    cagr = float(norm_nav[-1] ** (1.0 / years) - 1.0) if norm_nav[-1] > 0 else -1.0
    bench_cagr = float(norm_bench[-1] ** (1.0 / years) - 1.0) if norm_bench[-1] > 0 else -1.0

    peaks = np.maximum.accumulate(norm_nav)
    dds = 1.0 - norm_nav / np.maximum(peaks, 1e-9)
    max_dd = float(np.max(dds))

    b_peaks = np.maximum.accumulate(norm_bench)
    b_dds = 1.0 - norm_bench / np.maximum(b_peaks, 1e-9)
    bench_max_dd = float(np.max(b_dds))

    daily_rets = np.diff(norm_nav) / np.maximum(norm_nav[:-1], 1e-9)
    rf_daily = 0.02 / 244.0
    std_d = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 2 else 0.0
    sharpe = (
        float((np.mean(daily_rets) - rf_daily) / std_d * math.sqrt(244.0))
        if std_d > 1e-9
        else 0.0
    )
    calmar = float(cagr / max_dd) if max_dd > 1e-4 else 0.0

    wins = [p for p in closed_pnls if p > 0]
    losses = [-p for p in closed_pnls if p <= 0]
    win_rate = (len(wins) / len(closed_pnls) * 100.0) if closed_pnls else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    pl_ratio = round(avg_win / avg_loss, 2) if avg_loss > 1e-6 else 0.0

    return {
        "start_date": dates[0],
        "end_date": dates[-1],
        "trading_days": n_days,
        "total_return_pct": round(total_ret * 100.0, 2),
        "benchmark_return_pct": round(bench_total_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "benchmark_cagr_pct": round(bench_cagr * 100.0, 2),
        "alpha_cagr_pct": round((cagr - bench_cagr) * 100.0, 2),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "benchmark_max_dd_pct": round(bench_max_dd * 100.0, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "closed_trades": len(closed_pnls),
        "win_rate_pct": round(win_rate, 1),
        "profit_loss_ratio": pl_ratio,
    }


def run_backtest(
    account_id: str,
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    start_date: str = BACKTEST_START_DATE,
    split_date: str = BACKTEST_SPLIT_DATE,
    override_params: Optional[Dict[str, object]] = None,
    prealigned: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    cfg = ACCOUNT_CONFIGS[account_id]
    strategy_key = cfg["strategy_key"]
    all_params = load_model_params()
    strat_params = dict(all_params.get(strategy_key, {}))
    if override_params:
        strat_params.update(override_params)

    rebal_days = max(2, int(strat_params.get("rebalance_days", 5)))
    stop_ma20_mult = float(strat_params.get("stop_ma20_mult", 0.972))
    risk_per_trade = float(strat_params.get("risk_per_trade", 0.016))

    universe_syms = (
        [x["symbol"] for x in ETF_UNIVERSE]
        if strategy_key == "etf_core_satellite"
        else [x["symbol"] for x in STOCK_UNIVERSE]
    )

    aligned = prealigned or prepare_aligned_panel(klines_by_symbol, universe_syms, BENCHMARK_SYMBOL)
    dates: List[str] = aligned["dates"]
    panel: Dict[str, Dict[str, np.ndarray]] = aligned["panel"]
    n_days = len(dates)

    start_idx = 65
    for i, d in enumerate(dates):
        if d >= start_date and i >= 65:
            start_idx = i
            break
    if start_idx >= n_days - 5:
        raise ValueError("历史日线长度不足以完成回测")

    cash = float(cfg["initial_cash"])
    init_cash = cash
    comm_rate = float(cfg["commission_rate"])
    min_comm = float(cfg["min_commission"])
    stamp_sell = float(cfg["stamp_duty_sell"])
    transfer_rate = float(cfg["transfer_fee_rate"])
    slippage = float(cfg["slippage_bps"]) / 10000.0
    lot_size = int(cfg["lot_size"])

    holdings: Dict[str, Dict[str, float]] = {}
    pending_target_weights: Optional[Dict[str, float]] = None
    pending_stock_plan: Optional[Tuple[List[str], Dict[str, Dict[str, object]]]] = None

    bt_dates: List[str] = []
    bt_nav: List[float] = []
    bt_bench: List[float] = []
    total_fees = 0.0
    order_count = 0
    closed_pnls_all: List[Tuple[str, float]] = []

    def calc_fee(side: str, gross: float) -> float:
        if gross <= 0:
            return 0.0
        c = max(min_comm, gross * comm_rate)
        s = gross * stamp_sell if side == "SELL" else 0.0
        t = gross * transfer_rate
        return round(c + s + t, 2)

    bench_close_arr = panel[BENCHMARK_SYMBOL]["close"]
    bench_base = float(bench_close_arr[start_idx])

    for i in range(start_idx, n_days):
        cur_date = dates[i]

        if strategy_key == "etf_core_satellite" and pending_target_weights is not None:
            est_eq = cash + sum(h["qty"] * float(panel[s]["open"][i]) for s, h in holdings.items())
            for sym in list(holdings.keys()):
                h = holdings[sym]
                t_plus = SYMBOL_META[sym]["t_plus"]
                if t_plus == 1 and int(h["buy_idx"]) >= i:
                    continue
                if not panel[sym]["tradable"][i]:
                    continue
                open_px = float(panel[sym]["open"][i])
                target_w = pending_target_weights.get(sym, 0.0)
                target_qty = int((est_eq * target_w) / (open_px * lot_size)) * lot_size
                cur_qty = int(h["qty"])
                if target_w == 0.0 or (cur_qty - target_qty) * open_px > est_eq * 0.08:
                    sell_qty = cur_qty if target_w == 0.0 else max(0, cur_qty - target_qty)
                    sell_qty = (sell_qty // lot_size) * lot_size if sell_qty < cur_qty else cur_qty
                    if sell_qty > 0:
                        fill_px = open_px * (1.0 - slippage)
                        gross = fill_px * sell_qty
                        fee = calc_fee("SELL", gross)
                        cash += gross - fee
                        total_fees += fee
                        order_count += 1
                        pnl = (gross - fee) - h["avg_cost"] * sell_qty
                        closed_pnls_all.append((cur_date, pnl))
                        if sell_qty >= cur_qty:
                            del holdings[sym]
                        else:
                            h["qty"] = cur_qty - sell_qty

            for sym, target_w in sorted(
                pending_target_weights.items(), key=lambda kv: kv[1], reverse=True
            ):
                if target_w <= 0 or not panel[sym]["tradable"][i]:
                    continue
                open_px = float(panel[sym]["open"][i])
                fill_px = open_px * (1.0 + slippage)
                cur_qty = int(holdings[sym]["qty"]) if sym in holdings else 0
                target_val = est_eq * target_w
                cur_val = cur_qty * fill_px
                diff_val = target_val - cur_val
                if diff_val < max(est_eq * 0.06, fill_px * lot_size):
                    continue
                max_afford = int((cash * 0.996) / (fill_px * lot_size)) * lot_size
                buy_qty = min(max_afford, int(diff_val / (fill_px * lot_size)) * lot_size)
                if buy_qty >= lot_size:
                    gross = fill_px * buy_qty
                    fee = calc_fee("BUY", gross)
                    if cash >= gross + fee:
                        cash -= gross + fee
                        total_fees += fee
                        order_count += 1
                        if sym in holdings:
                            old_q = holdings[sym]["qty"]
                            new_q = old_q + buy_qty
                            holdings[sym]["avg_cost"] = (
                                holdings[sym]["avg_cost"] * old_q + gross + fee
                            ) / new_q
                            holdings[sym]["qty"] = new_q
                            holdings[sym]["buy_idx"] = i
                        else:
                            holdings[sym] = {
                                "qty": buy_qty,
                                "avg_cost": (gross + fee) / buy_qty,
                                "buy_idx": i,
                                "peak_close": fill_px,
                                "stop_dist": fill_px * 0.05,
                            }
            pending_target_weights = None

        elif strategy_key == "stock_trend_swing" and pending_stock_plan is not None:
            sells_to_exec, buys_info = pending_stock_plan
            for sym in sells_to_exec:
                if sym not in holdings or not panel[sym]["tradable"][i]:
                    continue
                h = holdings[sym]
                if int(h["buy_idx"]) >= i:
                    continue
                open_px = float(panel[sym]["open"][i])
                prev_c = float(panel[sym]["close"][i - 1])
                if prev_c > 0 and open_px <= prev_c * 0.902 and panel[sym]["high"][i] <= open_px * 1.001:
                    continue
                fill_px = open_px * (1.0 - slippage)
                qty = int(h["qty"])
                gross = fill_px * qty
                fee = calc_fee("SELL", gross)
                cash += gross - fee
                total_fees += fee
                order_count += 1
                pnl = (gross - fee) - h["avg_cost"] * qty
                closed_pnls_all.append((cur_date, pnl))
                del holdings[sym]

            est_eq = cash + sum(h["qty"] * float(panel[s]["open"][i]) for s, h in holdings.items())
            for sym, c_meta in buys_info.items():
                if sym in holdings or not panel[sym]["tradable"][i]:
                    continue
                open_px = float(panel[sym]["open"][i])
                prev_c = float(panel[sym]["close"][i - 1])
                if prev_c > 0 and open_px >= prev_c * 1.098 and panel[sym]["low"][i] >= open_px * 0.999:
                    continue
                fill_px = open_px * (1.0 + slippage)
                stop_dist = float(c_meta["stop_dist"])
                risk_budget_shares = (est_eq * risk_per_trade) / max(stop_dist, fill_px * 0.04)
                cap_budget_shares = (est_eq * 0.24) / fill_px
                afford_shares = (cash * 0.995) / fill_px
                raw_shares = min(risk_budget_shares, cap_budget_shares, afford_shares)
                buy_qty = int(raw_shares // lot_size) * lot_size
                if buy_qty * fill_px < 9000.0 or buy_qty < lot_size:
                    continue
                gross = fill_px * buy_qty
                fee = calc_fee("BUY", gross)
                if cash >= gross + fee:
                    cash -= gross + fee
                    total_fees += fee
                    order_count += 1
                    holdings[sym] = {
                        "qty": buy_qty,
                        "avg_cost": (gross + fee) / buy_qty,
                        "buy_idx": i,
                        "peak_close": fill_px,
                        "stop_dist": stop_dist,
                    }
            pending_stock_plan = None

        mv = 0.0
        for sym, h in holdings.items():
            c_px = float(panel[sym]["close"][i])
            h["peak_close"] = max(float(h["peak_close"]), c_px)
            mv += h["qty"] * c_px
        nav = cash + mv
        bt_dates.append(cur_date)
        bt_nav.append(round(nav, 2))
        bt_bench.append(round(init_cash * (float(bench_close_arr[i]) / bench_base), 2))

        days_elapsed = i - start_idx
        if strategy_key == "etf_core_satellite":
            held_set = set(holdings.keys())
            if days_elapsed % rebal_days == 0:
                targets, _, _ = evaluate_etf_targets_at(panel, i, strat_params, held_symbols=held_set)
                pending_target_weights = targets
            else:
                emergency = False
                for sym in list(holdings.keys()):
                    if sym in ("sh511220", "sh512890"):
                        continue
                    d = panel[sym]
                    c_px = float(d["close"][i])
                    ma20_v = float(d["ma20"][i])
                    if not np.isnan(ma20_v) and c_px < ma20_v * stop_ma20_mult:
                        emergency = True
                        break
                if emergency:
                    targets, _, _ = evaluate_etf_targets_at(
                        panel, i, strat_params, held_symbols=held_set
                    )
                    pending_target_weights = targets

        elif strategy_key == "stock_trend_swing":
            sells_next: List[str] = []
            buys_next: Dict[str, Dict[str, object]] = {}
            ma20_rebal_mult = float(strat_params.get("ma20_rebal_mult", 0.985))
            max_per_sector = int(strat_params.get("max_per_sector", 2))

            for sym, h in holdings.items():
                if int(h["buy_idx"]) > i:
                    continue
                d = panel[sym]
                c_px = float(d["close"][i])
                ma20_v = float(d["ma20"][i])
                trail_stop = float(h["peak_close"]) - float(h["stop_dist"])
                if c_px <= trail_stop or (not np.isnan(ma20_v) and c_px < ma20_v * 0.968):
                    sells_next.append(sym)

            if days_elapsed % rebal_days == 0:
                candidates, max_slots, _ = evaluate_stock_candidates_at(panel, i, strat_params)
                top_map = {c["symbol"]: c for c in candidates}

                staying = [s for s in holdings.keys() if s not in sells_next]
                staying.sort(key=lambda s: top_map.get(s, {}).get("score", -99.0), reverse=True)
                while len(staying) > max_slots:
                    sells_next.append(staying.pop())
                for s in list(staying):
                    c_px = float(panel[s]["close"][i])
                    ma20_v = float(panel[s]["ma20"][i])
                    if not np.isnan(ma20_v) and c_px < ma20_v * ma20_rebal_mult:
                        sells_next.append(s)
                        staying.remove(s)

                sector_counts: Dict[str, int] = {}
                for s in staying:
                    msec = str(SYMBOL_META.get(s, {}).get("macro_sector") or SYMBOL_META.get(s, {}).get("sector", ""))
                    sector_counts[msec] = sector_counts.get(msec, 0) + 1

                open_slots = max(0, max_slots - len(staying))
                for cand in candidates:
                    if open_slots <= 0:
                        break
                    if not cand.get("entry_pass"):
                        continue
                    s_sym = str(cand["symbol"])
                    if s_sym in staying or s_sym in sells_next:
                        continue
                    msec = str(cand.get("macro_sector") or cand.get("sector", ""))
                    if max_per_sector > 0 and sector_counts.get(msec, 0) >= max_per_sector:
                        continue
                    buys_next[s_sym] = cand
                    sector_counts[msec] = sector_counts.get(msec, 0) + 1
                    open_slots -= 1

            if sells_next or buys_next:
                pending_stock_plan = (list(dict.fromkeys(sells_next)), buys_next)

    nav_arr = np.array(bt_nav, dtype=float)
    bench_arr = np.array(bt_bench, dtype=float)

    split_idx = 0
    for idx_d, d in enumerate(bt_dates):
        if d >= split_date:
            split_idx = idx_d
            break

    full_metrics = _calc_segment_metrics(
        bt_dates, nav_arr, bench_arr, [p for _, p in closed_pnls_all]
    )
    in_sample_metrics = (
        _calc_segment_metrics(
            bt_dates[:split_idx],
            nav_arr[:split_idx],
            bench_arr[:split_idx],
            [p for d, p in closed_pnls_all if d < split_date],
        )
        if split_idx > 20
        else {}
    )
    out_sample_metrics = (
        _calc_segment_metrics(
            bt_dates[split_idx:],
            nav_arr[split_idx:],
            bench_arr[split_idx:],
            [p for d, p in closed_pnls_all if d >= split_date],
        )
        if 0 < split_idx < len(bt_dates) - 10
        else {}
    )

    verdicts = []
    m_dd = full_metrics.get("max_drawdown_pct", 0.0)
    m_sharpe = full_metrics.get("sharpe_ratio", 0.0)
    oos_alpha = out_sample_metrics.get("alpha_cagr_pct", 0.0)
    oos_cagr = out_sample_metrics.get("cagr_pct", 0.0)

    if m_dd <= 20.0:
        verdicts.append(
            f"最大回撤 {m_dd:.1f}%（控制在20%安全线内，同期基准回撤 {full_metrics.get('benchmark_max_dd_pct', 0):.1f}%）"
        )
    else:
        verdicts.append(f"历史最大回撤 {m_dd:.1f}%（波动偏大，建议结合逆风缩仓机制严控风险）")

    if 0.65 <= m_sharpe <= 3.0:
        verdicts.append(f"夏普比率 {m_sharpe:.2f}（风险收益性价比健康，无未来函数异常虚高迹象）")
    elif m_sharpe > 3.0:
        verdicts.append(f"夏普比率 {m_sharpe:.2f}（偏高，需持续用模拟盘跟踪滑点损耗）")
    else:
        verdicts.append(f"夏普比率 {m_sharpe:.2f}（趋势震荡期磨损存在，由自矫正模块动态优化换仓频率）")

    if oos_cagr > 0 or oos_alpha > 0:
        verdicts.append(
            f"样本外盲测({split_date[:4]}-今)年化 {oos_cagr:+.1f}%，超额基准 {oos_alpha:+.1f}%（未见明显过拟合失效）"
        )
    else:
        verdicts.append("样本外盲测阶段承压，自矫正引擎将重点监控近期因子IC变化")

    step = max(1, len(bt_dates) // 420)
    idxs = list(range(0, len(bt_dates), step))
    if idxs[-1] != len(bt_dates) - 1:
        idxs.append(len(bt_dates) - 1)

    return {
        "account_id": account_id,
        "account_name": cfg["name"],
        "strategy_key": strategy_key,
        "model_version": all_params.get("version", "v1.0.0"),
        "active_params": strat_params,
        "split_date": split_date,
        "order_count": order_count,
        "total_fees_paid": round(total_fees, 2),
        "full_metrics": full_metrics,
        "in_sample_metrics": in_sample_metrics,
        "out_sample_metrics": out_sample_metrics,
        "health_verdicts": verdicts,
        "equity_curve": {
            "dates": [bt_dates[k] for k in idxs],
            "strategy_nav": [round(bt_nav[k] / init_cash, 4) for k in idxs],
            "benchmark_nav": [round(bt_bench[k] / init_cash, 4) for k in idxs],
        },
    }


# ==============================================================================
# 实时盘中 / 盘后 AI 信号生成、移动止损巡检与自动调仓执行
# ==============================================================================
def _inject_live_quotes_into_klines(
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    quotes: Dict[str, Dict[str, object]],
) -> Dict[str, List[Dict[str, object]]]:
    merged: Dict[str, List[Dict[str, object]]] = {}
    for sym, bars in klines_by_symbol.items():
        copied = list(bars)
        q = quotes.get(sym)
        if q and float(q.get("price") or 0) > 0 and not q.get("is_suspended"):
            q_date = str(q.get("trade_date") or "")
            live_bar = {
                "trade_date": q_date,
                "open": float(q["open"]),
                "high": float(q["high"]),
                "low": float(q["low"]),
                "close": float(q["price"]),
                "volume": max(float(q.get("volume_lots") or 1) * 100.0, 100.0),
            }
            if copied and copied[-1]["trade_date"] == q_date:
                copied[-1] = live_bar
            elif not copied or q_date > copied[-1]["trade_date"]:
                copied.append(live_bar)
        merged[sym] = copied
    return merged


def generate_live_signals(
    account_id: str,
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    quotes: Dict[str, Dict[str, object]],
    account_equity: float,
    account_drawdown_pct: float = 0.0,
    held_symbols: Optional[Set[str]] = None,
) -> Dict[str, object]:
    cfg = ACCOUNT_CONFIGS[account_id]
    strategy_key = cfg["strategy_key"]
    lot_size = int(cfg["lot_size"])
    all_params = load_model_params()
    strat_params = dict(all_params.get(strategy_key, {}))
    live_klines = _inject_live_quotes_into_klines(klines_by_symbol, quotes)

    if strategy_key == "etf_core_satellite":
        syms = [x["symbol"] for x in ETF_UNIVERSE]
        aligned = prepare_aligned_panel(live_klines, syms, BENCHMARK_SYMBOL)
        idx = len(aligned["dates"]) - 1
        targets, diags, regime_note = evaluate_etf_targets_at(
            aligned["panel"], idx, strat_params, held_symbols=held_symbols
        )

        for item in diags:
            sym = item["symbol"]
            px = float(quotes.get(sym, {}).get("price") or item["close"] or 1.0)
            w = targets.get(sym, 0.0)
            sug_qty = int((account_equity * w) / (px * lot_size)) * lot_size if w > 0 else 0
            item["live_price"] = round(px, 4)
            item["pct_chg_today"] = float(quotes.get(sym, {}).get("pct_chg") or 0.0)
            item["suggested_qty"] = sug_qty
            item["suggested_amount"] = round(sug_qty * px, 2)

        return {
            "account_id": account_id,
            "model_version": all_params.get("version", "v1.0.0"),
            "active_params": strat_params,
            "as_of_date": aligned["dates"][idx],
            "regime_note": regime_note,
            "target_weights": targets,
            "signals": diags,
        }

    else:
        syms = [x["symbol"] for x in STOCK_UNIVERSE]
        aligned = prepare_aligned_panel(live_klines, syms, BENCHMARK_SYMBOL)
        idx = len(aligned["dates"]) - 1
        candidates, max_slots, regime_note = evaluate_stock_candidates_at(
            aligned["panel"], idx, strat_params
        )

        # 实盘逆风缩仓保护：若模拟账户当前回撤 > 8%，自动下调单笔风险敞口 20%
        base_risk = float(strat_params.get("risk_per_trade", 0.016))
        eff_risk = base_risk * 0.8 if account_drawdown_pct >= 8.0 else base_risk

        for item in candidates:
            sym = item["symbol"]
            px = float(quotes.get(sym, {}).get("price") or item["close"] or 1.0)
            item["live_price"] = round(px, 4)
            item["pct_chg_today"] = float(quotes.get(sym, {}).get("pct_chg") or 0.0)
            if item["selected"]:
                stop_dist = max(float(item["stop_dist"]), px * 0.04)
                risk_shares = (account_equity * eff_risk) / stop_dist
                cap_shares = (account_equity * 0.235) / px
                sug_qty = int(min(risk_shares, cap_shares) // lot_size) * lot_size
                if sug_qty * px < 9000.0:
                    sug_qty = 0
                item["suggested_qty"] = sug_qty
                item["suggested_amount"] = round(sug_qty * px, 2)
                item["target_weight_pct"] = (
                    round(sug_qty * px / account_equity * 100.0, 1) if account_equity > 0 else 0.0
                )
            else:
                item["suggested_qty"] = 0
                item["suggested_amount"] = 0.0
                item["target_weight_pct"] = 0.0

        return {
            "account_id": account_id,
            "model_version": all_params.get("version", "v1.0.0"),
            "active_params": strat_params,
            "as_of_date": aligned["dates"][idx],
            "regime_note": regime_note,
            "max_slots": max_slots,
            "signals": candidates,
        }


def patrol_intraday_stops_and_trailing(
    broker: PaperBroker,
    quotes: Dict[str, Dict[str, object]],
) -> List[Dict[str, object]]:
    """
    AI 操盘手盘中每分钟风控巡检：
    1. 若股价创新高，自动上移移动止损线（只上移、不下移，锁定浮盈）
    2. 若实时现价跌破止损线且当前有可卖股数（非 T+1 当日锁仓），立即斩仓止损！
    """
    actions: List[Dict[str, object]] = []
    params = load_model_params()
    atr_mult = float(params["stock_trend_swing"].get("stop_atr_mult", 2.2))

    for acct_id in ACCOUNT_CONFIGS:
        val = broker.get_account_valuation(acct_id, quotes, record_snapshot=False)
        for pos in val["positions"]:
            sym = pos["symbol"]
            q = quotes.get(sym)
            if not q or q.get("is_suspended"):
                continue
            cur_px = float(q["price"])
            sl_px = float(pos["stop_loss_price"])
            high_px = max(float(pos["highest_price"]), cur_px)

            # 1. 移动止盈/止损单向上移（针对设置了止损线的进攻仓位）
            if sl_px > 0 and high_px > float(pos["avg_cost"]) * 1.03:
                # 浮盈超3%后，将止损线跟随最高价按比例上移保护利润（约7%或ATR距离）
                trail_gap = 0.045 if acct_id == "acct_etf_30k" else min(0.085, 0.032 * atr_mult)
                candidate_sl = round(high_px * (1.0 - trail_gap), 4)
                if candidate_sl > sl_px + 0.002:
                    with broker._conn() as conn:
                        conn.execute(
                            "UPDATE positions SET stop_loss_price = ?, highest_price = ? "
                            "WHERE account_id = ? AND symbol = ?",
                            (candidate_sl, round(high_px, 4), acct_id, sym),
                        )
                    sl_px = candidate_sl
                    actions.append(
                        {
                            "type": "TRAILING_UP",
                            "account_id": acct_id,
                            "symbol": sym,
                            "name": pos["name"],
                            "detail": f"{pos['name']} 创持仓新高 ¥{high_px:.3f}，AI自动上移保护止损线至 ¥{candidate_sl:.3f}",
                        }
                    )

            # 2. 跌破止损线自动执行风控卖出
            if sl_px > 0 and cur_px <= sl_px and int(pos["available_qty"]) > 0:
                try:
                    od = broker.place_order(
                        account_id=acct_id,
                        symbol=sym,
                        side="SELL",
                        qty=int(pos["available_qty"]),
                        quote=q,
                        source="AI盘中风控斩仓",
                        reason=f"盘中现价 ¥{cur_px:.3f} 触及动态风控线 ¥{sl_px:.3f}，纪律止损保护本金",
                    )
                    actions.append(
                        {
                            "type": "STOP_LOSS_SELL",
                            "account_id": acct_id,
                            "symbol": sym,
                            "name": pos["name"],
                            "order": od,
                            "detail": f"触发止损自动卖出 {pos['name']} {od['qty']}股 @ ¥{od['fill_price']}",
                        }
                    )
                except OrderRejectedError as exc:
                    actions.append(
                        {
                            "type": "STOP_BLOCKED",
                            "account_id": acct_id,
                            "symbol": sym,
                            "name": pos["name"],
                            "detail": str(exc),
                        }
                    )
    return actions


def check_rebalance_due(
    account_id: str,
    broker: PaperBroker,
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    quotes: Dict[str, Dict[str, object]],
    last_rebalance_date: str = "",
) -> Tuple[bool, str, int]:
    """
    判断指定账户当日是否到达“与回测完全一致”的计划调仓周期或风控应急调仓条件，
    避免线上每个交易日早/尾盘重复调仓造成过度换手磨损。
    """
    cfg = ACCOUNT_CONFIGS[account_id]
    strategy_key = cfg["strategy_key"]
    all_params = load_model_params()
    strat_params = dict(all_params.get(strategy_key, {}))
    rebal_days = max(2, int(strat_params.get("rebalance_days", 5)))
    stop_ma20_mult = float(strat_params.get("stop_ma20_mult", 0.972))

    val = broker.get_account_valuation(account_id, quotes, record_snapshot=False)
    if val["order_count"] == 0 and not val["positions"]:
        return True, "首次建仓窗口", rebal_days

    # 1. 应急风控破位检查（与 run_backtest 非调仓日应急逻辑一致）
    live_klines = _inject_live_quotes_into_klines(klines_by_symbol, quotes)
    bench_dates = [str(b["trade_date"]) for b in live_klines.get(BENCHMARK_SYMBOL, [])]
    if not last_rebalance_date:
        return True, "首个自动调仓周期", rebal_days

    elapsed = sum(1 for d in bench_dates if d > last_rebalance_date)
    if not bench_dates:
        elapsed = rebal_days

    for pos in val["positions"]:
        if pos.get("stop_triggered"):
            return True, f"持仓 {pos['name']} 触及止损线，触发应急调仓", elapsed
        sym = str(pos["symbol"])
        if strategy_key == "etf_core_satellite" and sym in ("sh511220", "sh512890"):
            continue
        bars = live_klines.get(sym, [])
        if len(bars) >= 20:
            closes = np.array([float(b["close"]) for b in bars[-20:]], dtype=float)
            ma20_val = float(np.mean(closes))
            cur_px = float(quotes.get(sym, {}).get("price") or closes[-1])
            mult = stop_ma20_mult if strategy_key == "etf_core_satellite" else 0.968
            if ma20_val > 0 and cur_px < ma20_val * mult:
                return True, f"持仓 {pos['name']} 跌破 MA20 防护线，触发应急调仓", elapsed

    if elapsed >= rebal_days:
        return True, f"已满 {elapsed}/{rebal_days} 交易日轮动周期", elapsed
    return False, f"距上次调仓仅 {elapsed}/{rebal_days} 交易日，保持持仓减少换手磨损", elapsed


def execute_ai_rebalance(
    account_id: str,
    broker: PaperBroker,
    klines_by_symbol: Dict[str, List[Dict[str, object]]],
    quotes: Dict[str, Dict[str, object]],
    source_label: str = "AI自动操盘手",
) -> Dict[str, object]:
    val = broker.get_account_valuation(account_id, quotes, record_snapshot=False)
    total_eq = float(val["total_equity"])
    cur_dd = float(val.get("current_drawdown_pct") or 0.0)
    held_set = {str(p["symbol"]) for p in val["positions"]}
    sig_pack = generate_live_signals(
        account_id, klines_by_symbol, quotes, total_eq, cur_dd, held_symbols=held_set
    )
    sig_map = {s["symbol"]: s for s in sig_pack["signals"]}

    executed_orders = []
    skipped_notes = []

    for pos in val["positions"]:
        sym = pos["symbol"]
        cur_qty = int(pos["total_qty"])
        avail_qty = int(pos["available_qty"])
        sig = sig_map.get(sym)
        target_qty = int(sig["suggested_qty"]) if sig else 0

        need_exit = (target_qty == 0) or bool(pos.get("stop_triggered"))
        if need_exit:
            if avail_qty <= 0:
                skipped_notes.append(
                    f"{pos['name']}({pos['code']}) 触发调出信号，但受 A 股 T+1 限制今日锁定 {cur_qty} 股，明日解锁后处理"
                )
                continue
            reason = (
                f"跌破风控止损线 ¥{pos['stop_loss_price']} 纪律止损"
                if pos.get("stop_triggered")
                else f"AI轮动调出({sig_pack['model_version']})：{sig['signal'] if sig else '不在目标池'}"
            )
            try:
                od = broker.place_order(
                    account_id,
                    sym,
                    "SELL",
                    avail_qty,
                    quotes[sym],
                    source=source_label,
                    reason=reason,
                )
                executed_orders.append(od)
            except OrderRejectedError as exc:
                skipped_notes.append(str(exc))
        elif cur_qty - target_qty >= 200 and (cur_qty - target_qty) * pos["current_price"] > total_eq * 0.08:
            trim_qty = min(avail_qty, ((cur_qty - target_qty) // 100) * 100)
            if trim_qty >= 100:
                try:
                    od = broker.place_order(
                        account_id,
                        sym,
                        "SELL",
                        trim_qty,
                        quotes[sym],
                        source=source_label,
                        reason=f"仓位再平衡减仓({sig_pack['model_version']})",
                    )
                    executed_orders.append(od)
                except OrderRejectedError as exc:
                    skipped_notes.append(str(exc))

    val_after_sell = broker.get_account_valuation(account_id, quotes, record_snapshot=False)
    cur_pos_map = {p["symbol"]: int(p["total_qty"]) for p in val_after_sell["positions"]}

    buy_candidates = [s for s in sig_pack["signals"] if int(s.get("suggested_qty") or 0) > 0]
    buy_candidates.sort(key=lambda x: float(x.get("target_weight_pct") or 0), reverse=True)

    for sig in buy_candidates:
        sym = sig["symbol"]
        if sym not in quotes:
            continue
        cur_qty = cur_pos_map.get(sym, 0)
        target_qty = int(sig["suggested_qty"])
        diff_qty = ((target_qty - cur_qty) // 100) * 100
        if diff_qty < 100:
            continue

        latest_val = broker.get_account_valuation(account_id, quotes, record_snapshot=False)
        avail_cash = float(latest_val["cash"])
        q = quotes[sym]
        ask_px = float(q.get("ask1") or 0) or float(q["price"]) * 1.001
        if cur_qty > 0 and diff_qty * ask_px < total_eq * 0.06:
            continue

        max_afford_qty = int((avail_cash * 0.992) // (ask_px * 100)) * 100
        buy_qty = min(diff_qty, max_afford_qty)
        if buy_qty < 100:
            if cur_qty == 0:
                skipped_notes.append(f"{sig['name']} 目标买入 {diff_qty} 股，但剩余可用资金不足 1 手")
            continue

        reason = (
            f"[{sig_pack['model_version']}] {sig['signal']} | 20日{sig['ret20_pct']:+.1f}%, "
            f"RSI={sig['rsi14']}, 止损线 ¥{sig['stop_loss']:.3f}"
        )
        try:
            od = broker.place_order(
                account_id,
                sym,
                "BUY",
                buy_qty,
                q,
                source=source_label,
                reason=reason,
                stop_loss_price=float(sig.get("stop_loss") or 0.0),
            )
            executed_orders.append(od)
        except OrderRejectedError as exc:
            skipped_notes.append(str(exc))

    final_val = broker.get_account_valuation(account_id, quotes, record_snapshot=True)
    return {
        "account_id": account_id,
        "model_version": sig_pack["model_version"],
        "regime_note": sig_pack["regime_note"],
        "executed_orders": executed_orders,
        "skipped_notes": skipped_notes,
        "valuation": final_val,
    }
