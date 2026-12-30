# -*- coding: utf-8 -*-
r"""
PlanA 长程 AI 操盘与模型自矫正一键巡检脚本 (daily_ops.py)
供后台定时自动化任务 (Scheduled Automation) 或手动命令行调用：
1. 增量同步全市场标的池最新前复权日线 + 拉取实时五档盘口行情
2. 执行盘中/尾盘风控止损巡检与移动止盈上移
3. 执行滚动因子 IC 诊断与 Walk-Forward 防过拟合模型自矫正
4. 按最新矫正后的量化模型对【3万ETF仓】与【15万主板个股仓】自动执行虚拟买卖调仓
5. 输出结构化中文《AI 操盘与模型进化日报》至 e:\planA\reports\
"""
from __future__ import annotations

import argparse
from pathlib import Path

from calibrator import QuantCalibrator
from config import ACCOUNT_CONFIGS, BASE_DIR, BENCHMARK_SYMBOL, ETF_UNIVERSE, STOCK_UNIVERSE
from market_data import MarketDataService, get_cn_now, get_trading_session_status, is_trading_day
from notifier import CloudNotifier
from paper_broker import PaperBroker
from strategies import (
    check_rebalance_due,
    execute_ai_rebalance,
    generate_live_signals,
    patrol_intraday_stops_and_trailing,
)

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

ACCOUNT_REBAL_FIELD = {
    "acct_etf_30k": "last_etf_rebalance_date",
    "acct_stock_150k": "last_stock_rebalance_date",
}


def run_daily_cycle(
    skip_calibration: bool = False,
    force_run: bool = False,
    force_rebalance: bool = False,
) -> dict:
    now_cn = get_cn_now()
    date_str = now_cn.strftime("%Y-%m-%d")
    time_str = now_cn.strftime("%Y-%m-%d %H:%M:%S")

    # 第一重休市拦截：周末与内置国务院法定节假日表（零网络开销直接跳过）
    static_ok, static_reason = is_trading_day(now_cn)
    if not static_ok and not force_run:
        msg = f"[SKIP_NON_TRADING_DAY] 今日 {date_str} 为 {static_reason}，A股不开盘，AI 操盘手自动休眠跳过。"
        print(msg)
        return {"skipped": True, "reason": static_reason, "time": time_str}

    mds = MarketDataService()
    broker = PaperBroker()
    cal = QuantCalibrator()
    notifier = CloudNotifier()

    # 第二重休市拦截：拉取基准指数实时盘口核验交易所交易日期（防跨年/临时休市遗漏）
    if not force_run:
        bench_check = mds.fetch_realtime_quotes([BENCHMARK_SYMBOL]).get(BENCHMARK_SYMBOL)
        live_ok, live_reason = is_trading_day(now_cn, benchmark_quote=bench_check)
        if not live_ok:
            msg = f"[SKIP_NON_TRADING_DAY] 今日 {date_str} 核验为 {live_reason}，A股未开盘，AI 操盘手自动休眠跳过。"
            print(msg)
            return {"skipped": True, "reason": live_reason, "time": time_str}

    universe_syms = list(
        dict.fromkeys(
            [BENCHMARK_SYMBOL]
            + [x["symbol"] for x in ETF_UNIVERSE]
            + [x["symbol"] for x in STOCK_UNIVERSE]
        )
    )
    # 包含任何手动持仓标的
    with broker._conn() as conn:
        extra = [str(r["symbol"]) for r in conn.execute("SELECT DISTINCT symbol FROM positions").fetchall()]
    all_tracked = list(dict.fromkeys(universe_syms + extra))

    print(f"[{time_str}] 1. 正在增量同步日线与实时五档行情...")
    mds.sync_universe(universe_syms, start_date="2019-01-01")
    klines_map = {sym: mds.get_cached_klines(sym, "2019-01-01") for sym in universe_syms}
    quotes = mds.fetch_realtime_quotes(all_tracked)
    session = get_trading_session_status(now_cn, benchmark_quote=quotes.get(BENCHMARK_SYMBOL))

    print("2. 正在执行风控止损巡检与移动止损线上移...")
    stop_actions = patrol_intraday_stops_and_trailing(broker, quotes)
    for act in stop_actions:
        cal.log_event(act["type"], act["detail"], act["account_id"], act)

    cal_result = None
    if not skip_calibration:
        print("3. 正在运行滚动因子 IC 诊断与 Walk-Forward 防过拟合模型自矫正...")
        cal_result = cal.run_calibration(klines_map, broker=broker, apply_changes=True)
        print(f"   >> {cal_result['summary']}")

    print("4. 正在按调仓周期与风控信号检查双账户自动操盘调仓...")
    settings = cal.get_autopilot_settings()
    rebal_results = {}
    for acct_id in ACCOUNT_CONFIGS:
        rebal_field = ACCOUNT_REBAL_FIELD.get(acct_id, "")
        last_rebal = str(settings.get(rebal_field) or "") if rebal_field else ""
        is_due, due_reason, _ = check_rebalance_due(
            acct_id, broker, klines_map, quotes, last_rebalance_date=last_rebal
        )
        if not is_due and not force_rebalance:
            val = broker.get_account_valuation(acct_id, quotes, record_snapshot=True)
            held_set = {str(p["symbol"]) for p in val["positions"]}
            sig = generate_live_signals(
                acct_id, klines_map, quotes, val["total_equity"], val["current_drawdown_pct"], held_symbols=held_set
            )
            rebal_results[acct_id] = {
                "account_id": acct_id,
                "model_version": sig["model_version"],
                "regime_note": sig["regime_note"],
                "executed_orders": [],
                "skipped_notes": [f"未到计划调仓周期：{due_reason}"],
                "valuation": val,
            }
            cal.log_event("REBALANCE_SKIPPED", f"日常巡检跳过换仓：{due_reason}", acct_id)
            continue

        res = execute_ai_rebalance(
            acct_id, broker, klines_map, quotes, source_label="AI长程自动操盘"
        )
        if rebal_field:
            cal.update_autopilot_settings(**{rebal_field: date_str})
        rebal_results[acct_id] = res
        od_cnt = len(res["executed_orders"])
        if od_cnt > 0:
            names = ", ".join(
                f"{o['side']} {o['name']} {o['qty']}股@¥{o['fill_price']}"
                for o in res["executed_orders"]
            )
            cal.log_event(
                "AUTO_TRADE",
                f"自动成交 {od_cnt} 笔（{due_reason}）: {names}",
                acct_id,
                {"orders": res["executed_orders"]},
            )
        else:
            cal.log_event(
                "PATROL_HOLD",
                f"巡检完成（{due_reason}）：当前持仓符合模型[{res['model_version']}]最优配置，无需换手磨损",
                acct_id,
                {"skipped": res["skipped_notes"]},
            )

    cal.update_autopilot_settings(last_patrol_time=time_str)

    # 5. 生成持久化中文操盘复盘日报
    bench_q = quotes.get(BENCHMARK_SYMBOL, {})
    lines = [
        f"# PlanA AI 操盘手与模型自矫正日报 ({date_str})",
        "",
        f"- **执行时间**：`{time_str}`（市场状态：{session['phase']}）",
        f"- **沪深300ETF基准**：`¥{bench_q.get('price', '--')}`（今日涨跌 `{bench_q.get('pct_chg', 0):+.2f}%`）",
    ]
    if cal_result:
        ic = cal_result["factor_ic"]
        lines.extend(
            [
                f"- **当前模型版本**：`{cal_result['new_version']}`（{'本次已自动进化升级' if cal_result['upgraded'] else '参数处于最优稳态'}）",
                "",
                "## 一、 近期市场风格与因子有效性诊断 (近60交易日 Rank IC)",
                "",
                f"- **ETF 轮动池 IC**：20日短动量 `{ic['etf_pool_ic']['mom20_ic']:+.4f}` | 60日中趋势 `{ic['etf_pool_ic']['mom60_ic']:+.4f}` | 低波因子 `{ic['etf_pool_ic']['lowvol_ic']:+.4f}`",
                f"- **主板个股池 IC**：20日短动量 `{ic['stock_pool_ic']['mom20_ic']:+.4f}` | 60日中趋势 `{ic['stock_pool_ic']['mom60_ic']:+.4f}` | 低波因子 `{ic['stock_pool_ic']['lowvol_ic']:+.4f}`",
                f"- **AI 风格解读**：{ic['interpretation']}",
                f"- **模型校准结论**：{cal_result['summary']}",
                "",
            ]
        )

    lines.append("## 二、 双模拟账户实时净值与今日操盘动作")
    lines.append("")
    notify_summary_lines = [
        f"沪深300ETF: ¥{bench_q.get('price', '--')} ({bench_q.get('pct_chg', 0):+.2f}%)"
    ]
    for acct_id, res in rebal_results.items():
        v = res["valuation"]
        notify_summary_lines.append(
            f"- {v['name']}: ¥{v['total_equity']:,.2f} (累计 {v['total_return_pct']:+.2f}%, 今日 ¥{v['today_pnl']:+,.2f}, 成交 {len(res['executed_orders'])} 笔)"
        )
        lines.extend(
            [
                f"### {v['name']}",
                f"- **总资产**：`¥{v['total_equity']:,.2f}` | **累计盈亏**：`¥{v['total_pnl']:+,.2f} ({v['total_return_pct']:+.2f}%)` | **今日盈亏**：`¥{v['today_pnl']:+,.2f}`",
                f"- **仓位占比**：`{v['position_ratio_pct']}%`（可用现金 `¥{v['cash']:,.2f}`）| **最大回撤**：`{v['max_drawdown_pct']:.2f}%` | **累计税费**：`¥{v['total_fees_paid']:.2f}`",
                f"- **AI 策略总纲**：{res['regime_note']}",
            ]
        )
        if res["executed_orders"]:
            lines.append("- **本次自动执行委托**：")
            for o in res["executed_orders"]:
                lines.append(
                    f"  - `[{o['side']}]` **{o['name']}({o['code']})** `{o['qty']}`股 @ `¥{o['fill_price']}`（税费 `¥{o['fees']['total_fee']}`）— {o['reason']}"
                )
        else:
            lines.append("- **本次自动执行委托**：无新增换仓（保持既有最优持仓，避免无效手续费磨损）")
        if res["skipped_notes"]:
            for note in res["skipped_notes"]:
                lines.append(f"  - *风控/规则备注*：{note}")

        if v["positions"]:
            lines.append("- **当前持仓明细**：")
            for p in v["positions"]:
                lines.append(
                    f"  - **{p['name']}({p['code']})**：持仓 `{p['total_qty']}`股（可卖 `{p['available_qty']}`股），成本 `¥{p['avg_cost']}` → 现价 `¥{p['current_price']}`，浮盈亏 `¥{p['unrealized_pnl']:+,.2f} ({p['unrealized_pct']:+.2f}%)`，止损线 `¥{p['stop_loss_price']}`"
                )
        lines.append("")

    report_md = "\n".join(lines)
    dated_path = REPORTS_DIR / f"{date_str}_ai_ops.md"
    latest_path = REPORTS_DIR / "latest_ops_report.md"
    dated_path.write_text(report_md, encoding="utf-8")
    latest_path.write_text(report_md, encoding="utf-8")
    print(f"5. 日报已生成: {dated_path}")

    if cal_result:
        notify_summary_lines.append(f"模型校准: {cal_result['summary']}")
    notifier.send(f"PlanA 量化巡检日报 ({date_str})", "\n".join(notify_summary_lines), level="REPORT")

    return {
        "time": time_str,
        "session": session,
        "stop_actions": stop_actions,
        "calibration": cal_result,
        "rebalance": rebal_results,
        "report_path": str(dated_path),
    }


def main():
    parser = argparse.ArgumentParser(description="PlanA AI 自动操盘与模型自矫正巡检")
    parser.add_argument("--no-calibrate", action="store_true", help="仅执行操盘调仓，跳过参数校准")
    parser.add_argument("--force", action="store_true", help="在休市日强制运行复盘或测试")
    parser.add_argument("--force-rebalance", action="store_true", help="忽略调仓周期节流，强制执行一次调仓评估")
    args = parser.parse_args()
    run_daily_cycle(
        skip_calibration=args.no_calibrate,
        force_run=args.force,
        force_rebalance=args.force_rebalance,
    )


if __name__ == "__main__":
    main()
