# -*- coding: utf-8 -*-
"""
PlanA 双轨 AI 量化模拟系统 - 全局配置
包含：双模拟账户费率规则、ETF 标的池（区分 T+0 / T+1）、沪深主板个股池、策略与风控参数。
"""
import json
import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SEED_DATA_DIR = BASE_DIR / "data"

# 在 Cloud Run 无状态/只读源码挂载环境下，自动将种子历史日线数据库复制到可写的 /tmp/plana_data
if os.environ.get("K_SERVICE"):
    DATA_DIR = Path(os.environ.get("PLAN_A_DATA_DIR", "/tmp/plana_data"))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SEED_DATA_DIR.exists():
        for fname in ("plana_quant.db", "model_params.json", "backtest_cache.json"):
            src = SEED_DATA_DIR / fname
            dst = DATA_DIR / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
else:
    DATA_DIR = SEED_DATA_DIR
    DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "plana_quant.db"

SERVER_HOST = os.environ.get("PLAN_A_HOST", "0.0.0.0" if os.environ.get("K_SERVICE") else "127.0.0.1")
SERVER_PORT = int(os.environ.get("PORT", "8080" if os.environ.get("K_SERVICE") else "8868"))

# Firebase / Firestore 配置（从工作区 firebase-applet-config.json 自动加载）
FIREBASE_CONFIG_PATH = BASE_DIR / "firebase-applet-config.json"
FIREBASE_WEB_CONFIG = {}
if FIREBASE_CONFIG_PATH.exists():
    try:
        FIREBASE_WEB_CONFIG = json.loads(FIREBASE_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        FIREBASE_WEB_CONFIG = {}

FIREBASE_PROJECT_ID = os.environ.get(
    "FIREBASE_PROJECT_ID", str(FIREBASE_WEB_CONFIG.get("projectId") or "")
).strip()
FIRESTORE_DATABASE_ID = os.environ.get(
    "FIRESTORE_DATABASE_ID", str(FIREBASE_WEB_CONFIG.get("firestoreDatabaseId") or "")
).strip()
# 允许执行写操作（下单/调仓/重置/校准）的 Google 账号邮箱（非密配置；留空则允许任意已验证 Firebase 登录用户）
OWNER_EMAIL = os.environ.get("PLAN_A_OWNER_EMAIL", "").strip().lower()

# 实时告警推送配置（支持飞书/钉钉/企业微信/Telegram/通用Webhook）
WEBHOOK_URL = os.environ.get("PLAN_A_WEBHOOK_URL", "").strip()
WEBHOOK_TYPE = os.environ.get("PLAN_A_WEBHOOK_TYPE", "auto").strip().lower()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

# 业绩比较基准：沪深300ETF（前复权含分红收益，对比最公允）
BENCHMARK_SYMBOL = "sh510300"
BENCHMARK_NAME = "沪深300基准"

# ==============================================================================
# 账户 A 标的池：场内 ETF（0门槛、免印花税、支持跨境/黄金/国债 T+0）
# ==============================================================================
ETF_UNIVERSE = [
    {
        "symbol": "sh512890",
        "code": "512890",
        "name": "红利低波ETF",
        "role": "core",
        "sector": "高股息红利",
        "t_plus": 1,
        "limit_pct": 0.10,
    },
    {
        "symbol": "sh510300",
        "code": "510300",
        "name": "沪深300ETF",
        "role": "offensive",
        "sector": "A股大盘蓝筹",
        "t_plus": 1,
        "limit_pct": 0.10,
    },
    {
        "symbol": "sz159915",
        "code": "159915",
        "name": "创业板ETF",
        "role": "offensive",
        "sector": "成长与新能源",
        "t_plus": 1,
        "limit_pct": 0.20,
    },
    {
        "symbol": "sh588000",
        "code": "588000",
        "name": "科创50ETF",
        "role": "offensive",
        "sector": "硬科技科创",
        "t_plus": 1,
        "limit_pct": 0.20,
    },
    {
        "symbol": "sh512480",
        "code": "512480",
        "name": "半导体ETF",
        "role": "offensive",
        "sector": "芯片半导体",
        "t_plus": 1,
        "limit_pct": 0.10,
    },
    {
        "symbol": "sz159941",
        "code": "159941",
        "name": "纳指ETF",
        "role": "offensive",
        "sector": "跨境美股科技(T+0)",
        "t_plus": 0,
        "limit_pct": 0.10,
    },
    {
        "symbol": "sh518880",
        "code": "518880",
        "name": "黄金ETF",
        "role": "offensive",
        "sector": "黄金抗通胀(T+0)",
        "t_plus": 0,
        "limit_pct": 0.10,
    },
    {
        "symbol": "sh511220",
        "code": "511220",
        "name": "城投债ETF",
        "role": "shelter",
        "sector": "短久期债券避险(T+0)",
        "t_plus": 0,
        "limit_pct": 0.10,
    },
]

# ==============================================================================
# 账户 B 标的池：沪深主板高流动性代表个股（0开户门槛：不含300创业板与688科创板）
# 覆盖六大核心轮动板块，共 20 只主板流动性龙头（附 macro_sector 供行业集中度风控使用）
# ==============================================================================
STOCK_UNIVERSE = [
    # 1. 科技算力与电子制造
    {"symbol": "sh601138", "code": "601138", "name": "工业富联", "sector": "AI算力硬件", "macro_sector": "科技制造", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sz000977", "code": "000977", "name": "浪潮信息", "sector": "AI服务器", "macro_sector": "科技制造", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sz002475", "code": "002475", "name": "立讯精密", "sector": "消费电子", "macro_sector": "科技制造", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sz002371", "code": "002371", "name": "北方华创", "sector": "半导体设备", "macro_sector": "科技制造", "t_plus": 1, "limit_pct": 0.10},
    # 2. 电力电网与高端装备
    {"symbol": "sh600406", "code": "600406", "name": "国电南瑞", "sector": "特高压电网", "macro_sector": "电力装备", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sz002028", "code": "002028", "name": "思源电气", "sector": "电力设备", "macro_sector": "电力装备", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601766", "code": "601766", "name": "中国中车", "sector": "轨交装备", "macro_sector": "电力装备", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh600031", "code": "600031", "name": "三一重工", "sector": "工程机械", "macro_sector": "电力装备", "t_plus": 1, "limit_pct": 0.10},
    # 3. 新能源与智能汽车
    {"symbol": "sz002594", "code": "002594", "name": "比亚迪", "sector": "智能电车", "macro_sector": "新能源车", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601689", "code": "601689", "name": "拓普集团", "sector": "汽零机器人", "macro_sector": "新能源车", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601012", "code": "601012", "name": "隆基绿能", "sector": "光伏能源", "macro_sector": "新能源车", "t_plus": 1, "limit_pct": 0.10},
    # 4. 有色资源与能源高股息
    {"symbol": "sh601899", "code": "601899", "name": "紫金矿业", "sector": "黄金铜矿", "macro_sector": "资源能源", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601088", "code": "601088", "name": "中国神华", "sector": "煤炭高股息", "macro_sector": "资源能源", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh600900", "code": "600900", "name": "长江电力", "sector": "水电长牛", "macro_sector": "资源能源", "t_plus": 1, "limit_pct": 0.10},
    # 5. 消费家电与医药龙头
    {"symbol": "sz000333", "code": "000333", "name": "美的集团", "sector": "家电出海", "macro_sector": "消费医药", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh600276", "code": "600276", "name": "恒瑞医药", "sector": "创新医药", "macro_sector": "消费医药", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh600887", "code": "600887", "name": "伊利股份", "sector": "必选消费", "macro_sector": "消费医药", "t_plus": 1, "limit_pct": 0.10},
    # 6. 金融与周期航运（注意：剔除单手门槛>15万的高价股如茅台，确保15万账户能均衡分仓）
    {"symbol": "sh600036", "code": "600036", "name": "招商银行", "sector": "零售银行", "macro_sector": "金融航运", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601318", "code": "601318", "name": "中国平安", "sector": "保险核心", "macro_sector": "金融航运", "t_plus": 1, "limit_pct": 0.10},
    {"symbol": "sh601919", "code": "601919", "name": "中远海控", "sector": "全球航运", "macro_sector": "金融航运", "t_plus": 1, "limit_pct": 0.10},
]

SYMBOL_META = {item["symbol"]: item for item in (ETF_UNIVERSE + STOCK_UNIVERSE)}
CODE_TO_SYMBOL = {item["code"]: item["symbol"] for item in (ETF_UNIVERSE + STOCK_UNIVERSE)}

# ==============================================================================
# 双模拟账户配置（100% 还原真实 A 股交易摩擦与交收限制）
# ==============================================================================
ACCOUNT_CONFIGS = {
    "acct_etf_30k": {
        "account_id": "acct_etf_30k",
        "name": "账户A · 3万 ETF 核心卫星实战仓",
        "subtitle": "长线红利压舱 + 全球/行业ETF动量轮动 + 国债避险（免印花税，部分T+0）",
        "strategy_key": "etf_core_satellite",
        "initial_cash": 30000.0,
        "commission_rate": 0.00015,   # 万1.5 佣金
        "min_commission": 1.0,        # 主流券商 ETF 最低 1 元（比股票低）
        "stamp_duty_sell": 0.0,       # 场内 ETF 免征印花税！
        "transfer_fee_rate": 0.0,     # ETF 免过户费
        "slippage_bps": 3.0,          # 回测滑点 万分之3（实盘模拟优先取真实卖一/买一价）
        "lot_size": 100,
    },
    "acct_stock_150k": {
        "account_id": "acct_stock_150k",
        "name": "账户B · 15万 主板强势股波段仓",
        "subtitle": "主板趋势动量突破 + ATR动态移动止损 + 单笔风险锁死（含最低5元佣金与印花税）",
        "strategy_key": "stock_trend_swing",
        "initial_cash": 150000.0,
        "commission_rate": 0.00015,   # 万1.5 佣金
        "min_commission": 5.0,        # A 股个股严格执行单笔最低 5 元佣金！
        "stamp_duty_sell": 0.0005,    # 卖出单边征收 0.05%（万分之5）印花税
        "transfer_fee_rate": 0.00001, # 双边过户费 十万分之1
        "slippage_bps": 8.0,          # 个股回测滑点 万分之8（实盘模拟优先取真实卖一/买一价）
        "lot_size": 100,
    },
}

# 历史回测区间划分（严格区分样本内开发期 vs 样本外盲测期，防止过拟合）
BACKTEST_START_DATE = "2019-01-01"
BACKTEST_SPLIT_DATE = "2024-01-01"  # 2019-2023 为样本内，2024-至今 为样本外盲测！

# ==============================================================================
# A 股法定节假日休市日历（国务院 2026-2027 放假安排；注意：调休补班的周六周日 A 股同样休市！）
# 同时系统还配有“交易所实时盘口日期比对”双保险，2028+ 年即便未手动更新日历也能自动识别休市！
# ==============================================================================
CN_MARKET_HOLIDAYS = {
    # 2027 元旦
    "2027-01-01": "元旦",
    # 2027 春节 (2月5日除夕周五 至 2月13日周六，其中工作日休市如下)
    "2027-02-05": "春节(除夕)",
    "2027-02-08": "春节",
    "2027-02-09": "春节",
    "2027-02-10": "春节",
    "2027-02-11": "春节",
    "2027-02-12": "春节",
    # 2027 清明节
    "2027-04-05": "清明节",
    # 2027 劳动节 (5月1日周六 至 5月5日周三)
    "2027-05-03": "劳动节",
    "2027-05-04": "劳动节",
    "2027-05-05": "劳动节",
    # 2027 端午节
    "2027-06-09": "端午节",
    # 2027 中秋节
    "2027-09-15": "中秋节",
    # 2027 国庆节 (10月1日周五 至 10月7日周四)
    "2027-10-01": "国庆节",
    "2027-10-04": "国庆节",
    "2027-10-05": "国庆节",
    "2027-10-06": "国庆节",
    "2027-10-07": "国庆节",
}

