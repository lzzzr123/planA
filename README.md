# PlanA v2.0 双轨 AI 量化实时模拟与云端自动巡检系统

专为**零现金试错阶段**打造的 A 股量化研究、云端 7×24 实时盯盘与 AI 模型滚动自矫正系统。100% 还原 A 股真实交易规则与摩擦成本，直观对比 **3万 ETF 核心卫星策略** 与 **15万 主板强势股波段策略**。

---

## 一、 快速启动方法

### 1. Google Cloud Run + Firestore + GitHub Actions 每小时自动巡检（免账单 7×24 云端方案）
- 后端自动通过 `firebase-applet-config.json` 连接 **Firestore Enterprise (`plana-quant-db`)** 实现账本、持仓、日志与模型参数写穿持久化，并用 **Firebase Auth（Google 登录）** 保护所有操盘写接口。
- 仓库内置 [.github/workflows/hourly_cloud_patrol.yml](.github/workflows/hourly_cloud_patrol.yml)，每个 A 股交易日开盘期间每小时（`09:35 / 10:30 / 11:20 / 13:05 / 14:00 / 14:45`）及收盘后（`15:10`）自动唤醒 Cloud Run `/api/cron/tick`：
  - 关闭浏览器和本地电脑后仍会在云端自动盯盘、移动止损/破位斩仓、满周期调仓与盘后 Walk-Forward 模型自矫正。

### 2. 自有云端 VPS / Linux 服务器 Docker 一键启动（保留 SQLite + 实时告警）
```bash
cp .env.example .env
# 编辑 .env，按需填入飞书/钉钉/企微/Telegram 推送 Webhook
docker compose up -d --build
```
- 默认监听 `8868` 端口，数据与日报持久化挂载在 `./data` 和 `./reports`；容器内置 `/api/health` 健康检查与异常自动重启。

### 3. 本地 Windows / Mac 启动
- **方式 1（Windows 双击）**：双击 `启动量化看板.bat` 自动启动并打开页面。
- **方式 2（命令行）**：
  ```bash
  pip install -r requirements.txt
  python -u server.py
  ```
  访问 `http://127.0.0.1:8868`（不设 `PLAN_A_API_TOKEN` 时自动为本地免密模式）。
- 单独执行日常巡检与日报生成：`python daily_ops.py`（支持 `--no-calibrate`、`--force`、`--force-rebalance`）。

---

## 二、 v2.0 双账户策略与实测对比（2019-04 ~ 2026-12）

| 模拟账户 | 核心升级规则 (v2.0) | 全周期年化 (CAGR) | 最大回撤 | 夏普 / 卡玛 | 2024-2026 样本外年化 / 夏普 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **账户A · 3万 ETF 核心卫星** | `35%` 红利低波底仓 + **MA20 & MA60 双均线确认** + 混合动量过滤 + 破位切入 `511220` 城投债 ETF 避险 | **`+12.73%`** *(基准 +1.93%)* | **`13.35%`** *(原 18.80%)* | **`0.77 / 0.95`** | **`+13.44%` / `0.74`** *(原 +7.69% / 0.41)* |
| **账户B · 15万 主板强势股** | 沪深300大盘温度计 + **相对沪深300超额强度过滤** + **6大行业同板块≤2只** + `MA20×0.985` 抗噪音缓冲 + `2.4×ATR` 移动止损 | **`+12.93%`** *(基准 +1.93%)* | **`17.77%`** *(原 20.54%)* | **`0.74 / 0.73`** | **`+20.40%` / `1.12`** |

---

## 三、 云端实时守护与 AI 模型自矫正机制

- **盘中非阻塞巡检**：`server.py` 通过后台线程池执行每 60 秒一次的移动止损上移与破位斩仓，**绝不阻塞 Web 看盘接口**。
- **线上与回测调仓频率严格对齐**：早盘 `09:38` 与尾盘 `14:42` 窗口均先调用 `check_rebalance_due()` 核验距上次调仓是否满 `rebalance_days` 个交易日（或触发破位应急止损），杜绝高频无效换手磨损。
- **严格互斥 Walk-Forward + IC 引导自矫正 (`calibrator.py`)**：
  - 每个交易日 `15:05` 收盘后计算近 60 日 / 120 日 Rank IC，根据当前市场风格（中趋势 vs 短动量 vs 低波防御）动态构造受控候选邻域。
  - 在**历史锚定段**与**近 18 个月独立验证段**上全局评估所有候选，同时约束最大回撤红线与换手惩罚，仅当全局最优候选显著优于现行参数（`Δ > 1.0`）时平滑升级 `data/model_params.json`。
- **多通道实时告警 (`notifier.py`)**：支持飞书、钉钉、企业微信、Telegram 与通用 Webhook，在盘中触发止损/移动止盈、自动调仓成交、盘后模型进化升级时第一时间推送通知。

---

## 四、 目录结构

- `config.py`：标的池（含主板 6 大行业分组 `macro_sector`）、费率模型与云端安全/推送配置
- `market_data.py`：腾讯财经实时五档盘口 + 动态 2 年重叠前复权历史日线同步 + SQLite 缓存
- `paper_broker.py`：真实 A 股模拟撮合账本引擎（T+1/T+0、最低 5 元佣金、印花税、涨跌停拒单）
- `strategies.py`：v2.0 双轨量化策略信号、样本内外回测器与调仓周期一致性校验 (`check_rebalance_due`)
- `calibrator.py`：滚动因子 Rank IC 诊断 + 严格互斥 Walk-Forward 模型自矫正引擎
- `notifier.py`：飞书 / 钉钉 / 企业微信 / Telegram 实时告警推送模块
- `server.py` & `static/index.html`：Tornado 非阻塞云端服务、鉴权/Cron/健康检查接口与可视化看板
- `daily_ops.py` & `bootstrap.py`：定时巡检日报脚本与首次初始化建仓脚本
- `Dockerfile` & `docker-compose.yml` & `.env.example`：云端容器化一键部署配置
- `tests/test_engine.py`：单元测试（运行 `python -m unittest discover -s tests -v`）
