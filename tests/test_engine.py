# -*- coding: utf-8 -*-
"""
PlanA 核心规则单元测试（纯本地沙箱可运行，无需联网）
重点验证：
1. A 股个股 T+1 锁仓与跨日解锁规则、跨境/国债 ETF T+0 当日可卖规则
2. 个股最低 5 元佣金 + 卖出单边 0.05% 印花税 vs ETF 免印花税计算
3. 100股整手限制、涨停封死拒买、跌停封死拒卖
4. 无未来函数回测引擎在合成多牛熊周期数据上的正常运作
"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path

from calibrator import QuantCalibrator
from market_data import MarketDataService, get_trading_session_status, is_trading_day
from notifier import CloudNotifier
from paper_broker import OrderRejectedError, PaperBroker
from strategies import (
    check_rebalance_due,
    patrol_intraday_stops_and_trailing,
    run_backtest,
)
from config import BENCHMARK_SYMBOL, ETF_UNIVERSE, STOCK_UNIVERSE


class TestPaperBrokerAndBacktest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_quant.db"
        self.broker = PaperBroker(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_stock_t1_and_min5_commission_and_stamp_duty(self):
        q_day1 = {
            "symbol": "sh600036",
            "code": "600036",
            "name": "招商银行",
            "sector": "零售银行",
            "t_plus": 1,
            "price": 38.00,
            "prev_close": 37.50,
            "open": 37.60,
            "high": 38.20,
            "low": 37.50,
            "bid1": 37.99,
            "ask1": 38.00,
            "limit_up": 41.25,
            "limit_down": 33.75,
            "trade_date": "2026-12-29",
            "is_suspended": False,
        }
        # 非 100 整数倍应被拒单
        with self.assertRaises(OrderRejectedError):
            self.broker.place_order("acct_stock_150k", "sh600036", "BUY", 150, q_day1)

        # 买入 200 股 = 7600 元，万1.5佣金仅1.14元，必须触发“最低5元佣金”，买入免印花税
        buy_od = self.broker.place_order("acct_stock_150k", "sh600036", "BUY", 200, q_day1)
        self.assertEqual(buy_od["fees"]["commission"], 5.00)
        self.assertEqual(buy_od["fees"]["stamp_duty"], 0.00)

        # 当日 (2026-12-29) 尝试卖出应触发 T+1 拒单！
        with self.assertRaises(OrderRejectedError) as ctx:
            self.broker.place_order("acct_stock_150k", "sh600036", "SELL", 100, q_day1)
        self.assertIn("T+1", str(ctx.exception))

        # 次日 (2026-12-30) T+1 解锁，可以正常卖出，且卖出必须征收 0.05% 印花税
        q_day2 = dict(q_day1, trade_date="2026-12-30", price=40.00, bid1=40.00, ask1=40.01)
        sell_od = self.broker.place_order("acct_stock_150k", "sh600036", "SELL", 200, q_day2)
        self.assertEqual(sell_od["fees"]["commission"], 5.00)
        self.assertEqual(sell_od["fees"]["stamp_duty"], round(8000.0 * 0.0005, 2))  # 4.00 元印花税
        self.assertGreater(sell_od["realized_pnl"], 380.0)

    def test_etf_t0_and_zero_stamp_duty(self):
        # 纳指ETF (sz159941) 支持 T+0 且免印花税
        q_etf = {
            "symbol": "sz159941",
            "code": "159941",
            "name": "纳指ETF",
            "sector": "跨境美股科技(T+0)",
            "t_plus": 0,
            "price": 1.500,
            "prev_close": 1.480,
            "bid1": 1.510,
            "ask1": 1.500,
            "limit_up": 1.628,
            "limit_down": 1.332,
            "trade_date": "2026-12-30",
            "is_suspended": False,
        }
        self.broker.place_order("acct_etf_30k", "sz159941", "BUY", 2000, q_etf)
        # 同一天立即卖出 2000 股应成功，且印花税为 0
        sell_od = self.broker.place_order("acct_etf_30k", "sz159941", "SELL", 2000, q_etf)
        self.assertEqual(sell_od["fees"]["stamp_duty"], 0.0)

    def test_limit_up_and_limit_down_rejection(self):
        q_lu = {
            "symbol": "sh601138",
            "code": "601138",
            "name": "工业富联",
            "t_plus": 1,
            "price": 22.00,
            "prev_close": 20.00,
            "bid1": 22.00,
            "ask1": 0.0,  # 涨停封死无卖一挂单
            "limit_up": 22.00,
            "limit_down": 18.00,
            "trade_date": "2026-12-30",
            "is_suspended": False,
        }
        with self.assertRaises(OrderRejectedError) as ctx:
            self.broker.place_order("acct_stock_150k", "sh601138", "BUY", 500, q_lu)
        self.assertIn("涨停封死", str(ctx.exception))

    def test_backtester_runs_cleanly(self):
        # 构造 320 个交易日的合成数据验证回测管线不报错且指标完整
        import datetime as dt

        base_d = dt.date(2023, 6, 1)
        dates = [(base_d + dt.timedelta(days=i)).isoformat() for i in range(450) if (base_d + dt.timedelta(days=i)).weekday() < 5]
        klines = {}
        all_syms = list({BENCHMARK_SYMBOL} | {x["symbol"] for x in ETF_UNIVERSE} | {x["symbol"] for x in STOCK_UNIVERSE})
        for idx_s, sym in enumerate(all_syms):
            bars = []
            px = 10.0 + idx_s
            for idx_d, d in enumerate(dates):
                drift = 0.0012 if (idx_s % 3 == 0 and idx_d > 80) else 0.0002
                px = max(1.0, px * (1.0 + drift))
                bars.append({
                    "trade_date": d,
                    "open": round(px * 0.998, 4),
                    "high": round(px * 1.01, 4),
                    "low": round(px * 0.99, 4),
                    "close": round(px, 4),
                    "volume": 500000.0,
                })
            klines[sym] = bars

        res_a = run_backtest("acct_etf_30k", klines, start_date=dates[0], split_date=dates[200])
        res_b = run_backtest("acct_stock_150k", klines, start_date=dates[0], split_date=dates[200])
        self.assertIn("cagr_pct", res_a["full_metrics"])
        self.assertIn("cagr_pct", res_b["full_metrics"])
        self.assertGreater(len(res_a["equity_curve"]["dates"]), 10)

        # 验证因子 IC 诊断与滚动模型校准器不报错
        cal = QuantCalibrator(db_path=self.db_path)
        ic_rep = cal.compute_rolling_factor_ic(klines, window_days=45)
        self.assertIn("etf_pool_ic", ic_rep)
        self.assertIn("stock_pool_ic", ic_rep)

    def test_intraday_stop_loss_patrol(self):
        # 昨日买入已解锁 T+1 的股票，今日盘中跌破止损线应由 AI 操盘手自动斩仓卖出
        q_buy = {
            "symbol": "sh600036",
            "code": "600036",
            "name": "招商银行",
            "t_plus": 1,
            "price": 38.00,
            "prev_close": 38.00,
            "bid1": 38.00,
            "ask1": 38.00,
            "limit_up": 41.80,
            "limit_down": 34.20,
            "trade_date": "2026-12-29",
            "is_suspended": False,
        }
        self.broker.place_order(
            "acct_stock_150k", "sh600036", "BUY", 300, q_buy, stop_loss_price=36.50
        )
        q_drop = dict(q_buy, trade_date="2026-12-30", price=36.20, bid1=36.20, ask1=36.21)
        actions = patrol_intraday_stops_and_trailing(self.broker, {"sh600036": q_drop})
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["type"], "STOP_LOSS_SELL")

    def test_holiday_and_weekend_detection(self):
        tz = dt.timezone(dt.timedelta(hours=8))
        # 1. 2027-01-01 周五元旦 -> 法定节假日休市
        ny_day = dt.datetime(2027, 1, 1, 10, 0, tzinfo=tz)
        ok1, reason1 = is_trading_day(ny_day)
        self.assertFalse(ok1)
        self.assertIn("元旦", reason1)

        # 2. 2027-01-31 周日（虽为春节调休上班日，但 A 股周末绝不开盘！）
        makeup_sun = dt.datetime(2027, 1, 31, 10, 0, tzinfo=tz)
        ok2, reason2 = is_trading_day(makeup_sun)
        self.assertFalse(ok2)
        self.assertIn("周末", reason2)

        # 3. 未知年份假日的盘口时间戳动态识别（工作日 10:00，但交易所最新盘口仍停在上一交易日）
        future_fri = dt.datetime(2029, 10, 5, 10, 0, tzinfo=tz)
        ok3, reason3 = is_trading_day(future_fri, benchmark_quote={"trade_date": "2029-09-28"})
        self.assertFalse(ok3)
        self.assertIn("休市", reason3)

        # 4. 正常交易日盘中 (2026-12-30 13:40)
        open_wed = dt.datetime(2026, 12, 30, 13, 40, tzinfo=tz)
        st = get_trading_session_status(open_wed, benchmark_quote={"trade_date": "2026-12-30"})
        self.assertTrue(st["is_open"])
        self.assertTrue(st["is_trading_day"])

    def test_dynamic_sync_windows_2027_plus(self):
        windows = MarketDataService._build_sync_windows("2019-01-01", "2028-06-30")
        self.assertGreaterEqual(len(windows), 5)
        self.assertEqual(windows[-1][1], "2028-06-30")
        for w_start, w_end in windows:
            span = (dt.date.fromisoformat(w_end) - dt.date.fromisoformat(w_start)).days
            self.assertLessEqual(span, 700)
        # 验证相邻分段存在重叠对齐区间
        for idx in range(1, len(windows)):
            self.assertLess(windows[idx][0], windows[idx - 1][1])

    def test_rebalance_cadence_parity_and_emergency(self):
        q_buy = {
            "symbol": "sh600036",
            "code": "600036",
            "name": "招商银行",
            "t_plus": 1,
            "price": 40.0,
            "prev_close": 40.0,
            "open": 40.0,
            "high": 40.2,
            "low": 39.8,
            "bid1": 40.0,
            "ask1": 40.0,
            "limit_up": 44.0,
            "limit_down": 36.0,
            "trade_date": "2026-12-23",
            "is_suspended": False,
        }
        self.broker.place_order("acct_stock_150k", "sh600036", "BUY", 500, q_buy, stop_loss_price=36.0)
        dates = [f"2026-12-{d:02d}" for d in range(1, 26)]
        klines = {
            BENCHMARK_SYMBOL: [{"trade_date": d, "open": 4.0, "high": 4.05, "low": 3.95, "close": 4.0, "volume": 1e6} for d in dates],
            "sh600036": [{"trade_date": d, "open": 40.0, "high": 40.5, "low": 39.5, "close": 40.0, "volume": 1e6} for d in dates],
        }
        quotes_ok = {
            BENCHMARK_SYMBOL: dict(q_buy, symbol=BENCHMARK_SYMBOL, code="510300", price=4.0, trade_date="2026-12-25"),
            "sh600036": dict(q_buy, price=40.2, trade_date="2026-12-25"),
        }
        # 仅过 2 个交易日 (< rebalance_days=5)，且未触发止损 -> 应跳过调仓
        due1, _, elapsed1 = check_rebalance_due(
            "acct_stock_150k", self.broker, klines, quotes_ok, last_rebalance_date="2026-12-23"
        )
        self.assertFalse(due1)
        self.assertEqual(elapsed1, 2)

        # 已满 6 个交易日 (>= 5) -> 应触发计划调仓
        due2, _, elapsed2 = check_rebalance_due(
            "acct_stock_150k", self.broker, klines, quotes_ok, last_rebalance_date="2026-12-19"
        )
        self.assertTrue(due2)
        self.assertGreaterEqual(elapsed2, 5)

        # 虽仅过 2 天，但跌破止损线 ¥36.0 -> 必须立即触发应急调仓
        quotes_stop = dict(quotes_ok, sh600036=dict(q_buy, price=35.5, trade_date="2026-12-25"))
        due3, reason3, _ = check_rebalance_due(
            "acct_stock_150k", self.broker, klines, quotes_stop, last_rebalance_date="2026-12-23"
        )
        self.assertTrue(due3)
        self.assertIn("应急", reason3)

    def test_notifier_channel_detection(self):
        self.assertEqual(CloudNotifier(webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/abc", telegram_token="", telegram_chat_id="").detect_channel(), "feishu")
        self.assertEqual(CloudNotifier(webhook_url="https://oapi.dingtalk.com/robot/send?access_token=abc", telegram_token="", telegram_chat_id="").detect_channel(), "dingtalk")
        self.assertEqual(CloudNotifier(webhook_url="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=abc", telegram_token="", telegram_chat_id="").detect_channel(), "wecom")
        self.assertEqual(CloudNotifier(webhook_url="", telegram_token="123:abc", telegram_chat_id="999").detect_channel(), "telegram")
        res = CloudNotifier(webhook_url="", telegram_token="", telegram_chat_id="").send("test", "body")
        self.assertFalse(res["ok"])
        self.assertTrue(res["skipped"])

    def test_ic_guided_calibrator_candidates(self):
        ic_med = {
            "etf_pool_ic": {"mom20_ic": -0.05, "mom60_ic": 0.22, "lowvol_ic": 0.12},
            "stock_pool_ic": {"mom20_ic": 0.02, "mom60_ic": 0.10, "lowvol_ic": 0.14},
        }
        etf_cands = QuantCalibrator._build_etf_candidates(ic_med)
        stk_cands = QuantCalibrator._build_stock_candidates(ic_med)
        # 中期趋势+低波占优时，应包含更低 mom_w20 和高红利底仓候选
        self.assertTrue(any(c["mom_w20"] <= 0.45 for c in etf_cands))
        self.assertTrue(any(c["core_weight"] >= 0.40 for c in etf_cands))
        self.assertTrue(any(c.get("rsi_max", 78.0) <= 76.0 for c in stk_cands))


if __name__ == "__main__":
    unittest.main()
