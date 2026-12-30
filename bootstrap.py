# -*- coding: utf-8 -*-
"""
PlanA 数据初始化与双账户首次 AI 建仓脚本
1. 同步 28 只核心 ETF 与沪深主板标的 2019-至今 前复权日 K 线至本地 SQLite
2. 运行双轨策略 2019-2026 样本内外真实回测并打印“四大体检指标”
3. 拉取当前实时五档盘口行情，对尚无持仓的模拟账户执行首次 AI 量化建仓
"""
import json
from config import ACCOUNT_CONFIGS, BENCHMARK_SYMBOL, DATA_DIR, ETF_UNIVERSE, STOCK_UNIVERSE
from market_data import MarketDataService, get_trading_session_status
from paper_broker import PaperBroker
from strategies import execute_ai_rebalance, generate_live_signals, run_backtest


def main():
    mds = MarketDataService()
    broker = PaperBroker()

    all_symbols = list(
        dict.fromkeys(
            [BENCHMARK_SYMBOL]
            + [x["symbol"] for x in ETF_UNIVERSE]
            + [x["symbol"] for x in STOCK_UNIVERSE]
        )
    )
    print(f"[1/4] 正在同步 {len(all_symbols)} 只 A 股 ETF 与主板股票 2019-2026 前复权日线...")
    counts = mds.sync_universe(all_symbols, start_date="2019-01-01")
    print(f"      同步完成！示例条数: sh510300={counts.get('sh510300')} 根, sh600036={counts.get('sh600036')} 根")

    klines_map = {sym: mds.get_cached_klines(sym, "2019-01-01") for sym in all_symbols}

    print("[2/4] 正在运行双策略 2019-2026 无未来函数回测（含样本内 2019-2023 vs 样本外盲测 2024-2026）...")
    bt_cache = {}
    for acct_id in ACCOUNT_CONFIGS:
        bt = run_backtest(acct_id, klines_map)
        bt_cache[acct_id] = bt
        fm = bt["full_metrics"]
        ism = bt["in_sample_metrics"]
        osm = bt["out_sample_metrics"]
        print(f"  >> {bt['account_name']}:")
        print(
            f"     全周期({fm['start_date']}~{fm['end_date']}): 累计 {fm['total_return_pct']:+.2f}% | "
            f"年化 {fm['cagr_pct']:+.2f}% (基准 {fm['benchmark_cagr_pct']:+.2f}%) | "
            f"最大回撤 {fm['max_drawdown_pct']:.2f}% (基准 {fm['benchmark_max_dd_pct']:.2f}%) | "
            f"夏普 {fm['sharpe_ratio']:.2f}"
        )
        if ism and osm:
            print(
                f"     样本内(2019-2023)年化: {ism['cagr_pct']:+.2f}% | "
                f"样本外盲测(2024-2026)年化: {osm['cagr_pct']:+.2f}% (超额 {osm['alpha_cagr_pct']:+.2f}%)"
            )

    (DATA_DIR / "backtest_cache.json").write_text(
        json.dumps(bt_cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[3/4] 正在拉取 A 股实时五档盘口行情...")
    session_info = get_trading_session_status()
    quotes = mds.fetch_realtime_quotes(all_symbols)
    print(f"      当前时段: {session_info['phase']} | 成功获取 {len(quotes)} 只标的实时盘口")

    print("[4/4] 检查并为模拟双账户执行首次 AI 量化信号建仓...")
    for acct_id in ACCOUNT_CONFIGS:
        val = broker.get_account_valuation(acct_id, quotes, record_snapshot=False)
        if val["order_count"] == 0:
            res = execute_ai_rebalance(acct_id, broker, klines_map, quotes)
            print(
                f"  >> {val['name']} 完成首次 AI 建仓: 成交 {len(res['executed_orders'])} 笔 | "
                f"总资产 ¥{res['valuation']['total_equity']:,.2f} | 仓位 {res['valuation']['position_ratio_pct']}%"
            )
            for od in res["executed_orders"]:
                print(
                    f"     [{od['side']}] {od['name']}({od['code']}) {od['qty']}股 @ ¥{od['fill_price']} "
                    f"(手续费 ¥{od['fees']['total_fee']:.2f})"
                )
        else:
            sig = generate_live_signals(acct_id, klines_map, quotes, val["total_equity"])
            print(f"  >> {val['name']} 已有持仓 ({len(val['positions'])} 只)，最新状态: {sig['regime_note']}")


if __name__ == "__main__":
    main()
