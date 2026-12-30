# -*- coding: utf-8 -*-
"""
PlanA AI 量化模型实时诊断与滚动防过拟合自矫正引擎 (Calibrator & Operator Journal)
核心能力：
1. 滚动因子有效性监控 (Rolling Rank IC)：计算近 60 日 / 120 日【20日短动量、60日中趋势、低波动因子】对未来 5 日收益的秩相关系数 (IC)。
2. 模拟实盘反馈闭环：统计真实模拟交割单的胜率、盈亏比、摩擦成本占比与账户实时回撤。
3. 双窗口防过拟合参数自矫正 (Walk-Forward Calibration)：
   同时约束【2019-今 全周期最大回撤安全线】与【近18个月近期市场风格适应度】，
   仅当综合目标函数显著提升 (>= 阈值) 时才平滑升级 model_params.json 版本号，拒绝频繁抖动过拟合。
4. 持久化存储 AI 操盘日志 (autopilot_logs) 与模型进化记录 (calibration_logs)。
"""
from __future__ import annotations

from contextlib import contextmanager
import json
try:
    import sqlite3
except ImportError:
    from pysqlite3 import dbapi2 as sqlite3  # type: ignore
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import ACCOUNT_CONFIGS, BENCHMARK_SYMBOL, DATA_DIR, DB_PATH, ETF_UNIVERSE, STOCK_UNIVERSE
from market_data import get_cn_now
from paper_broker import PaperBroker
from strategies import (
    load_model_params,
    prepare_aligned_panel,
    run_backtest,
    save_model_params,
)


def _rank_array(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(arr), dtype=float)
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4:
        return 0.0
    rx = _rank_array(x)
    ry = _rank_array(y)
    sx = np.std(rx)
    sy = np.std(ry)
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


class QuantCalibrator:
    def __init__(self, db_path=DB_PATH):
        self.db_path = str(db_path)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    enabled INTEGER NOT NULL DEFAULT 1,
                    intraday_stop_patrol INTEGER NOT NULL DEFAULT 1,
                    auto_rebalance INTEGER NOT NULL DEFAULT 1,
                    auto_calibrate INTEGER NOT NULL DEFAULT 1,
                    last_morning_run TEXT NOT NULL DEFAULT '',
                    last_afternoon_run TEXT NOT NULL DEFAULT '',
                    last_calibration_date TEXT NOT NULL DEFAULT '',
                    last_patrol_time TEXT NOT NULL DEFAULT '',
                    last_etf_rebalance_date TEXT NOT NULL DEFAULT '',
                    last_stock_rebalance_date TEXT NOT NULL DEFAULT '',
                    last_hourly_slot TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # 兼容存量数据库平滑升级：补齐按账户记录上次调仓日期与每小时巡检槽位字段
            existing_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(autopilot_settings)").fetchall()
            }
            for new_col in ("last_etf_rebalance_date", "last_stock_rebalance_date", "last_hourly_slot"):
                if new_col not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE autopilot_settings ADD COLUMN {new_col} TEXT NOT NULL DEFAULT ''"
                    )
            row = conn.execute("SELECT id FROM autopilot_settings WHERE id = 1").fetchone()
            if not row:
                conn.execute("INSERT INTO autopilot_settings (id, enabled) VALUES (1, 1)")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS autopilot_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_time TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    account_id TEXT NOT NULL DEFAULT 'ALL',
                    summary TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS calibration_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cal_time TEXT NOT NULL,
                    old_version TEXT NOT NULL,
                    new_version TEXT NOT NULL,
                    upgraded INTEGER NOT NULL,
                    factor_ic_json TEXT NOT NULL,
                    old_params_json TEXT NOT NULL,
                    new_params_json TEXT NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )

    # ==========================================================================
    # AI 操盘手设置与日志查询
    # ==========================================================================
    def get_autopilot_settings(self) -> Dict[str, object]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM autopilot_settings WHERE id = 1").fetchone()
        return {
            "enabled": bool(r["enabled"]),
            "intraday_stop_patrol": bool(r["intraday_stop_patrol"]),
            "auto_rebalance": bool(r["auto_rebalance"]),
            "auto_calibrate": bool(r["auto_calibrate"]),
            "last_morning_run": r["last_morning_run"],
            "last_afternoon_run": r["last_afternoon_run"],
            "last_calibration_date": r["last_calibration_date"],
            "last_patrol_time": r["last_patrol_time"],
            "last_etf_rebalance_date": r["last_etf_rebalance_date"],
            "last_stock_rebalance_date": r["last_stock_rebalance_date"],
            "last_hourly_slot": r["last_hourly_slot"],
        }

    def update_autopilot_settings(self, **kwargs) -> Dict[str, object]:
        allowed = {
            "enabled",
            "intraday_stop_patrol",
            "auto_rebalance",
            "auto_calibrate",
            "last_morning_run",
            "last_afternoon_run",
            "last_calibration_date",
            "last_patrol_time",
            "last_etf_rebalance_date",
            "last_stock_rebalance_date",
            "last_hourly_slot",
        }
        updates = {k: (int(v) if isinstance(v, bool) else v) for k, v in kwargs.items() if k in allowed}
        if updates:
            cols = ", ".join(f"{k} = ?" for k in updates.keys())
            with self._conn() as conn:
                conn.execute(
                    f"UPDATE autopilot_settings SET {cols} WHERE id = 1",
                    list(updates.values()),
                )
        return self.get_autopilot_settings()

    def log_event(
        self,
        event_type: str,
        summary: str,
        account_id: str = "ALL",
        details: Optional[Dict[str, object]] = None,
    ) -> None:
        now_s = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO autopilot_logs (log_time, event_type, account_id, summary, details_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    now_s,
                    event_type,
                    account_id,
                    summary,
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )

    def get_recent_logs(self, limit: int = 40) -> Dict[str, object]:
        with self._conn() as conn:
            op_rows = conn.execute(
                "SELECT * FROM autopilot_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            cal_rows = conn.execute(
                "SELECT * FROM calibration_logs ORDER BY id DESC LIMIT 15"
            ).fetchall()
        cal_list = []
        for r in cal_rows:
            d = dict(r)
            d["upgraded"] = bool(d["upgraded"])
            d["factor_ic"] = json.loads(d.pop("factor_ic_json", "{}"))
            d["old_params"] = json.loads(d.pop("old_params_json", "{}"))
            d["new_params"] = json.loads(d.pop("new_params_json", "{}"))
            cal_list.append(d)
        return {
            "autopilot_settings": self.get_autopilot_settings(),
            "active_model": load_model_params(),
            "operator_logs": [dict(r) for r in op_rows],
            "calibration_history": cal_list,
        }

    # ==========================================================================
    # 因子滚动 Rank IC 诊断（评估近期市场到底是动量市、反转市还是防守低波市）
    # ==========================================================================
    def compute_rolling_factor_ic(
        self,
        klines_by_symbol: Dict[str, List[Dict[str, object]]],
        window_days: int = 60,
    ) -> Dict[str, object]:
        stock_syms = [x["symbol"] for x in STOCK_UNIVERSE]
        etf_syms = [x["symbol"] for x in ETF_UNIVERSE if x["role"] == "offensive"]

        def _calc_pool_ic(syms: List[str]) -> Dict[str, float]:
            aligned = prepare_aligned_panel(klines_by_symbol, syms, BENCHMARK_SYMBOL)
            n = len(aligned["dates"])
            panel = aligned["panel"]
            start = max(65, n - window_days - 5)
            end = n - 5
            if end <= start:
                return {"mom20_ic": 0.0, "mom60_ic": 0.0, "lowvol_ic": 0.0}

            ic_20, ic_60, ic_lv = [], [], []
            for t in range(start, end, 3):
                r20_list, r60_list, lv_list, fwd_list = [], [], [], []
                for s in syms:
                    d = panel[s]
                    if not d["tradable"][t] or np.isnan(d["ma60"][t]) or np.isnan(d["vol20"][t]):
                        continue
                    c_now = float(d["close"][t])
                    c_20 = float(d["close"][t - 20])
                    c_60 = float(d["close"][t - 60])
                    c_fwd = float(d["close"][t + 5])
                    if min(c_now, c_20, c_60, c_fwd) <= 0:
                        continue
                    r20_list.append(c_now / c_20 - 1.0)
                    r60_list.append(c_now / c_60 - 1.0)
                    lv_list.append(-float(d["vol20"][t]))
                    fwd_list.append(c_fwd / c_now - 1.0)
                if len(fwd_list) >= 5:
                    fwd_arr = np.array(fwd_list)
                    ic_20.append(_spearman_corr(np.array(r20_list), fwd_arr))
                    ic_60.append(_spearman_corr(np.array(r60_list), fwd_arr))
                    ic_lv.append(_spearman_corr(np.array(lv_list), fwd_arr))
            return {
                "mom20_ic": round(float(np.mean(ic_20)) if ic_20 else 0.0, 4),
                "mom60_ic": round(float(np.mean(ic_60)) if ic_60 else 0.0, 4),
                "lowvol_ic": round(float(np.mean(ic_lv)) if ic_lv else 0.0, 4),
            }

        etf_ic = _calc_pool_ic(etf_syms)
        stock_ic = _calc_pool_ic(stock_syms)

        # 生成人类可读的因子风格解读
        notes = []
        if etf_ic["mom60_ic"] > etf_ic["mom20_ic"] + 0.03:
            notes.append("ETF池中期趋势(60日IC)显著强于短期动量(20日IC)，偏向稳拿中线主升、减少短线追涨换手")
        elif etf_ic["mom20_ic"] > 0.05:
            notes.append("ETF池短期动量效应活跃(20日IC为正)，适合灵敏捕捉强势品种轮动")
        else:
            notes.append("ETF池短期动量偏弱或震荡均值回归，红利底仓与债券避险过滤尤为关键")

        if stock_ic["lowvol_ic"] > 0.05:
            notes.append("主板个股低波防御因子IC占优，市场偏好稳健低波龙头，宜严控追高RSI阈值")
        elif stock_ic["mom20_ic"] > 0.04:
            notes.append("主板个股短期趋势突破持续性良好，动量波段因子有效")
        else:
            notes.append("主板个股近期处于板块快速轮动/震荡洗盘期，宜依靠大盘温度计控仓与ATR止损防守")

        return {
            "window_days": window_days,
            "etf_pool_ic": etf_ic,
            "stock_pool_ic": stock_ic,
            "interpretation": "；".join(notes),
        }

    # ==========================================================================
    # 双窗口滚动防过拟合模型参数自矫正 (Walk-Forward Self-Calibration)
    # ==========================================================================
    @staticmethod
    def _bump_version(ver: str) -> str:
        parts = ver.lstrip("vV").split(".")
        try:
            major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
            return f"v{major}.{minor + 1}.{patch}"
        except Exception:
            return "v1.1.0"

    @staticmethod
    def _score_backtest(bt: Dict[str, object], max_dd_cap: float) -> float:
        """
        严格互斥双窗口评分（历史锚定段 in_sample + 近期验证段 out_sample，无区间重叠重复计分），
        同时约束最大回撤安全线与换手磨损，防止高换手过拟合。
        """
        ism = bt.get("in_sample_metrics") or {}
        osm = bt.get("out_sample_metrics") or {}
        fm = bt.get("full_metrics") or {}
        if not ism or not osm or not fm:
            return -999.0
        is_dd = float(ism.get("max_drawdown_pct", 99.0))
        oos_dd = float(osm.get("max_drawdown_pct", 99.0))
        full_dd = float(fm.get("max_drawdown_pct", 99.0))
        orders = float(bt.get("order_count", 0))

        # 硬风控红线：全周期及近期窗口任一突破回撤上限即强惩罚淘汰
        dd_penalty = (
            max(0.0, full_dd - max_dd_cap) * 3.5
            + max(0.0, oos_dd - max_dd_cap) * 2.5
        )
        # 温和换手惩罚：同等收益下优先更低磨损的稳定参数
        turnover_penalty = 0.003 * orders
        score = (
            0.40 * float(ism.get("cagr_pct", 0.0))
            + 0.50 * float(osm.get("cagr_pct", 0.0))
            + 5.5 * float(ism.get("sharpe_ratio", 0.0))
            + 6.0 * float(osm.get("sharpe_ratio", 0.0))
            + 3.0 * float(fm.get("calmar_ratio", 0.0))
            - 0.40 * is_dd
            - 0.50 * oos_dd
            - dd_penalty
            - turnover_penalty
        )
        return round(score, 4)

    @staticmethod
    def _build_etf_candidates(ic_report: Dict[str, object]) -> List[Dict[str, object]]:
        """根据近 60 日 ETF 因子 IC 动态构造受控搜索邻域（真 IC 引导，拒绝盲目穷举）。"""
        etf_ic = ic_report.get("etf_pool_ic") or {}
        m20_ic = float(etf_ic.get("mom20_ic", 0.0))
        m60_ic = float(etf_ic.get("mom60_ic", 0.0))
        lv_ic = float(etf_ic.get("lowvol_ic", 0.0))

        # 稳态基准邻域（全部继承 v2.0 双均线 MA60 + 混合动量确认）
        candidates: List[Dict[str, object]] = [
            {"mom_w20": 0.55, "rebalance_days": 5, "core_weight": 0.35, "hold_hysteresis": 0.0, "require_ma60": True, "use_blend_filter": True},
            {"mom_w20": 0.50, "rebalance_days": 5, "core_weight": 0.35, "hold_hysteresis": 0.15, "require_ma60": True, "use_blend_filter": True},
            {"mom_w20": 0.55, "rebalance_days": 5, "core_weight": 0.35, "hold_hysteresis": 0.20, "require_ma60": True, "use_blend_filter": False},
        ]
        # 若中期 60 日趋势 IC 占优：向中线权重与防抖滞回倾斜
        if m60_ic > m20_ic + 0.03:
            candidates.extend([
                {"mom_w20": 0.45, "rebalance_days": 5, "core_weight": 0.35, "hold_hysteresis": 0.10, "require_ma60": True, "use_blend_filter": True},
                {"mom_w20": 0.40, "rebalance_days": 6, "core_weight": 0.35, "hold_hysteresis": 0.15, "require_ma60": True, "use_blend_filter": True},
            ])
        # 若短期 20 日动量 IC 活跃：允许略偏灵敏的短期动量权重
        elif m20_ic > 0.05:
            candidates.extend([
                {"mom_w20": 0.60, "rebalance_days": 5, "core_weight": 0.35, "hold_hysteresis": 0.0, "require_ma60": True, "use_blend_filter": True},
                {"mom_w20": 0.65, "rebalance_days": 5, "core_weight": 0.30, "hold_hysteresis": 0.10, "require_ma60": True, "use_blend_filter": True},
            ])
        # 若低波防御因子 IC 占优：补充高红利压舱候选
        if lv_ic > 0.05:
            candidates.append(
                {"mom_w20": 0.50, "rebalance_days": 5, "core_weight": 0.40, "hold_hysteresis": 0.15, "require_ma60": True, "use_blend_filter": True}
            )
        return candidates

    @staticmethod
    def _build_stock_candidates(ic_report: Dict[str, object]) -> List[Dict[str, object]]:
        """根据近 60 日主板个股因子 IC 动态构造受控搜索邻域。"""
        stk_ic = ic_report.get("stock_pool_ic") or {}
        m20_ic = float(stk_ic.get("mom20_ic", 0.0))
        m60_ic = float(stk_ic.get("mom60_ic", 0.0))
        lv_ic = float(stk_ic.get("lowvol_ic", 0.0))

        candidates: List[Dict[str, object]] = [
            {"mom_w20": 0.45, "stop_atr_mult": 2.4, "rebalance_days": 5, "bear_max_slots": 1, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2},
            {"mom_w20": 0.50, "stop_atr_mult": 2.4, "rebalance_days": 5, "bear_max_slots": 1, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2},
            {"mom_w20": 0.40, "stop_atr_mult": 2.5, "rebalance_days": 5, "bear_max_slots": 1, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2},
        ]
        if lv_ic > 0.05:
            candidates.extend([
                {"mom_w20": 0.45, "stop_atr_mult": 2.5, "rebalance_days": 5, "bear_max_slots": 0, "rsi_max": 76.0, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2},
                {"mom_w20": 0.40, "stop_atr_mult": 2.6, "rebalance_days": 5, "bear_max_slots": 1, "rsi_max": 76.0, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2},
            ])
        if m20_ic > 0.04 and m20_ic >= m60_ic:
            candidates.append(
                {"mom_w20": 0.60, "stop_atr_mult": 2.2, "rebalance_days": 5, "bear_max_slots": 1, "rsi_max": 78.0, "ma20_rebal_mult": 0.985, "require_rs_vs_bench": True, "max_per_sector": 2}
            )
        return candidates

    def run_calibration(
        self,
        klines_by_symbol: Dict[str, List[Dict[str, object]]],
        broker: Optional[PaperBroker] = None,
        apply_changes: bool = True,
    ) -> Dict[str, object]:
        """
        对 ETF 策略与主板个股策略执行严格互斥双窗口 Walk-Forward + IC 引导参数自矫正。
        修复旧版循环内滚动比较阈值带来的顺序依赖缺陷：先全局评估所有候选，再统一检验滞回升级门槛。
        """
        cur_params = load_model_params()
        old_ver = str(cur_params.get("version", "v2.0.0"))
        ic_report = self.compute_rolling_factor_ic(klines_by_symbol, window_days=60)
        ic_120 = self.compute_rolling_factor_ic(klines_by_symbol, window_days=120)
        ic_report["window_120_ic"] = {
            "etf_pool_ic": ic_120["etf_pool_ic"],
            "stock_pool_ic": ic_120["stock_pool_ic"],
        }

        etf_aligned = prepare_aligned_panel(
            klines_by_symbol, [x["symbol"] for x in ETF_UNIVERSE], BENCHMARK_SYMBOL
        )
        stock_aligned = prepare_aligned_panel(
            klines_by_symbol, [x["symbol"] for x in STOCK_UNIVERSE], BENCHMARK_SYMBOL
        )

        # 近 18 个月互斥样本外适应窗口起点
        all_dates = etf_aligned["dates"]
        recent_split = all_dates[max(120, len(all_dates) - 360)]
        hysteresis_margin = 1.0  # 必须全局综合分显著超出当前参数 >= 1.0 才升级

        # ---------------- 1. 校准账户 A (ETF 核心卫星策略) ----------------
        cur_etf_p = dict(cur_params["etf_core_satellite"])
        base_etf_bt = run_backtest(
            "acct_etf_30k",
            klines_by_symbol,
            split_date=recent_split,
            override_params=cur_etf_p,
            prealigned=etf_aligned,
        )
        base_etf_score = self._score_backtest(base_etf_bt, max_dd_cap=16.5)
        top_etf_score = base_etf_score
        top_etf_p = dict(cur_etf_p)

        etf_candidates = self._build_etf_candidates(ic_report)
        for cand in etf_candidates:
            trial_p = dict(cur_etf_p, **cand)
            bt = run_backtest(
                "acct_etf_30k",
                klines_by_symbol,
                split_date=recent_split,
                override_params=trial_p,
                prealigned=etf_aligned,
            )
            sc = self._score_backtest(bt, max_dd_cap=16.5)
            if sc > top_etf_score:
                top_etf_score = sc
                top_etf_p = trial_p

        best_etf_p = (
            top_etf_p if (top_etf_score > base_etf_score + hysteresis_margin) else dict(cur_etf_p)
        )

        # ---------------- 2. 校准账户 B (主板强势股波段策略) ----------------
        cur_stk_p = dict(cur_params["stock_trend_swing"])
        base_stk_bt = run_backtest(
            "acct_stock_150k",
            klines_by_symbol,
            split_date=recent_split,
            override_params=cur_stk_p,
            prealigned=stock_aligned,
        )
        base_stk_score = self._score_backtest(base_stk_bt, max_dd_cap=20.0)
        top_stk_score = base_stk_score
        top_stk_p = dict(cur_stk_p)

        stk_candidates = self._build_stock_candidates(ic_report)
        for cand in stk_candidates:
            trial_p = dict(cur_stk_p, **cand)
            bt = run_backtest(
                "acct_stock_150k",
                klines_by_symbol,
                split_date=recent_split,
                override_params=trial_p,
                prealigned=stock_aligned,
            )
            sc = self._score_backtest(bt, max_dd_cap=20.0)
            if sc > top_stk_score:
                top_stk_score = sc
                top_stk_p = trial_p

        best_stk_p = (
            top_stk_p if (top_stk_score > base_stk_score + hysteresis_margin) else dict(cur_stk_p)
        )

        # 结合模拟账户实际回撤反馈微调单笔风险敞口
        if broker is not None:
            with broker._conn() as conn:
                r_b = conn.execute(
                    "SELECT cash, peak_equity, max_drawdown_pct FROM accounts WHERE account_id='acct_stock_150k'"
                ).fetchone()
            if r_b and float(r_b["max_drawdown_pct"]) >= 10.0:
                best_stk_p["risk_per_trade"] = 0.013

        changed_diffs: List[str] = []
        for k, v in best_etf_p.items():
            if cur_etf_p.get(k) != v:
                changed_diffs.append(f"ETF.{k}: {cur_etf_p.get(k)} → {v}")
        for k, v in best_stk_p.items():
            if cur_stk_p.get(k) != v:
                changed_diffs.append(f"主板.{k}: {cur_stk_p.get(k)} → {v}")

        wf_audit = {
            "split_date": recent_split,
            "hysteresis_margin": hysteresis_margin,
            "etf": {
                "base_score": base_etf_score,
                "best_candidate_score": top_etf_score,
                "delta": round(top_etf_score - base_etf_score, 4),
                "candidates_tested": len(etf_candidates),
            },
            "stock": {
                "base_score": base_stk_score,
                "best_candidate_score": top_stk_score,
                "delta": round(top_stk_score - base_stk_score, 4),
                "candidates_tested": len(stk_candidates),
            },
        }

        upgraded = len(changed_diffs) > 0 and apply_changes
        new_ver = self._bump_version(old_ver) if upgraded else old_ver
        new_params = {
            "version": new_ver,
            "updated_at": get_cn_now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": (
                f"Walk-Forward 自适应升级: {', '.join(changed_diffs)}"
                if upgraded
                else f"Walk-Forward 校验稳健无需变更 (ETF Δ={wf_audit['etf']['delta']:+.2f}, 主板 Δ={wf_audit['stock']['delta']:+.2f})"
            ),
            "etf_core_satellite": best_etf_p if upgraded else cur_etf_p,
            "stock_trend_swing": best_stk_p if upgraded else cur_stk_p,
        }

        if upgraded:
            save_model_params(new_params)
            bt_cache = {
                "acct_etf_30k": run_backtest("acct_etf_30k", klines_by_symbol),
                "acct_stock_150k": run_backtest("acct_stock_150k", klines_by_symbol),
            }
            (DATA_DIR / "backtest_cache.json").write_text(
                json.dumps(bt_cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary = (
                f"模型升级 {old_ver} → {new_ver}：{'; '.join(changed_diffs)} "
                f"(WF提升 ETF {wf_audit['etf']['delta']:+.2f} / 主板 {wf_audit['stock']['delta']:+.2f})"
            )
        elif changed_diffs and not apply_changes:
            summary = (
                f"试算发现可升级方案（未应用）：{'; '.join(changed_diffs)} "
                f"(WF提升 ETF {wf_audit['etf']['delta']:+.2f} / 主板 {wf_audit['stock']['delta']:+.2f})"
            )
        else:
            summary = (
                f"模型保持 {old_ver} 最优稳态（WF检验 ETF Δ={wf_audit['etf']['delta']:+.2f}, "
                f"主板 Δ={wf_audit['stock']['delta']:+.2f} < 升级阈值 {hysteresis_margin}；"
                f"近期因子诊断：{ic_report['interpretation']}）"
            )

        now_s = get_cn_now().strftime("%Y-%m-%d %H:%M:%S")
        if apply_changes:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO calibration_logs
                    (cal_time, old_version, new_version, upgraded, factor_ic_json, old_params_json, new_params_json, summary)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_s,
                        old_ver,
                        new_ver,
                        1 if upgraded else 0,
                        json.dumps(ic_report, ensure_ascii=False),
                        json.dumps(cur_params, ensure_ascii=False),
                        json.dumps(new_params, ensure_ascii=False),
                        summary,
                    ),
                )
            self.update_autopilot_settings(last_calibration_date=now_s[:10])
            self.log_event(
                "MODEL_CALIBRATION",
                summary,
                "ALL",
                {"ic": ic_report, "diffs": changed_diffs, "walk_forward": wf_audit},
            )

        return {
            "cal_time": now_s,
            "old_version": old_ver,
            "new_version": new_ver,
            "upgraded": upgraded,
            "diffs": changed_diffs,
            "factor_ic": ic_report,
            "walk_forward": wf_audit,
            "summary": summary,
            "active_params": new_params,
        }
