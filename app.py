import datetime
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="港股 Stage 2 選股器（簡化實戰版）", layout="wide")

# ================= 固定參數與底池 =================
HK_TZ = ZoneInfo("Asia/Hong_Kong")
BATCH_SIZE = 80
AUTO_ADJUST = True  # 鎖定經派息及拆股調整價格
POOL_LAST_UPDATED = "2026-11-26"
CACHE_VERSION = "v11"  # v11：簡化回歸（連2日7分次日開市買入，不設40日觀察及大市鎖倉）

# 固定參考股票名單（359 隻）
HK_POOL_EXPANDED = list(dict.fromkeys([
    # 核心一線主力
    "0700.HK","9988.HK","3690.HK","1810.HK","0388.HK","1299.HK","0005.HK","0941.HK","9618.HK","2318.HK",
    "0939.HK","1398.HK","3988.HK","0883.HK","0857.HK","0386.HK","9888.HK","9999.HK","1024.HK","2015.HK",
    "9868.HK","1211.HK","0175.HK","2269.HK","0981.HK","0992.HK","2382.HK","0285.HK","6690.HK","2331.HK",
    "2020.HK","1929.HK","0027.HK","1928.HK","0001.HK","0002.HK","0003.HK","0016.HK","0066.HK","0101.HK",
    "0267.HK","0288.HK","0291.HK","0669.HK","0688.HK","0762.HK","0823.HK","0960.HK","0968.HK","1038.HK",
    "1093.HK","1109.HK","1113.HK","1177.HK","1997.HK","2313.HK","2319.HK","2628.HK","3968.HK","9961.HK",
    "9992.HK","9633.HK","6862.HK","2899.HK","1818.HK","3993.HK","1919.HK","1801.HK","6160.HK","1347.HK",
    "0268.HK","0772.HK","2018.HK","0012.HK","0017.HK","0019.HK","0020.HK","0135.HK","0168.HK","0177.HK",
    "0241.HK","0270.HK","0293.HK","0316.HK","0322.HK","0358.HK","0384.HK","0390.HK","0425.HK","0522.HK",
    "0683.HK","0728.HK","0780.HK","0788.HK","0836.HK","0868.HK","0902.HK","0914.HK","0916.HK","0966.HK",
    "0991.HK","1044.HK","1088.HK","1193.HK","1209.HK","1288.HK","1336.HK","1378.HK","1658.HK","1766.HK",
    "1800.HK","1876.HK","1913.HK","2328.HK","2333.HK","2359.HK","2388.HK","2601.HK","2688.HK","3328.HK",
    # 擴充中大型港股通活躍股
    "0004.HK","0006.HK","0008.HK","0011.HK","0014.HK","0023.HK","0038.HK","0069.HK","0081.HK","0083.HK",
    "0119.HK","0123.HK","0142.HK","0144.HK","0148.HK","0151.HK","0152.HK","0179.HK","0189.HK","0200.HK",
    "0220.HK","0257.HK","0272.HK","0286.HK","0297.HK","0303.HK","0308.HK","0317.HK","0323.HK","0338.HK",
    "0347.HK","0354.HK","0363.HK","0371.HK","0382.HK","0392.HK","0412.HK","0460.HK","0489.HK","0525.HK",
    "0546.HK","0548.HK","0551.HK","0552.HK","0570.HK","0576.HK","0586.HK","0590.HK","0598.HK","0604.HK",
    "0631.HK","0636.HK","0639.HK","0656.HK","0667.HK","0670.HK","0696.HK","0697.HK","0709.HK","0753.HK",
    "0763.HK","0777.HK","0787.HK","0817.HK","0819.HK","0853.HK","0855.HK","0856.HK","0867.HK","0880.HK",
    "0881.HK","0884.HK","0909.HK","0921.HK","0934.HK","0956.HK","0986.HK","0998.HK","1055.HK","1066.HK",
    "1070.HK","1071.HK","1072.HK","1099.HK","1112.HK","1114.HK","1128.HK","1133.HK","1138.HK","1157.HK",
    "1171.HK","1186.HK","1199.HK","1208.HK","1238.HK","1258.HK","1268.HK","1308.HK","1310.HK","1313.HK",
    "1316.HK","1339.HK","1357.HK","1359.HK","1368.HK","1385.HK","1415.HK","1448.HK","1478.HK","1513.HK",
    "1516.HK","1530.HK","1548.HK","1579.HK","1610.HK","1618.HK","1668.HK","1681.HK","1772.HK","1776.HK",
    "1787.HK","1797.HK","1798.HK","1816.HK","1821.HK","1833.HK","1877.HK","1880.HK","1882.HK","1888.HK",
    "1896.HK","1898.HK","1907.HK","1908.HK","1910.HK","1951.HK","1952.HK","1958.HK","1963.HK","1972.HK",
    "1999.HK","2005.HK","2009.HK","2038.HK","2057.HK","2096.HK","2126.HK","2155.HK","2158.HK","2162.HK",
    "2186.HK","2196.HK","2202.HK","2208.HK","2238.HK","2252.HK","2255.HK","2268.HK","2282.HK","2285.HK",
    "2314.HK","2338.HK","2343.HK","2357.HK","2367.HK","2380.HK","2386.HK","2400.HK","2418.HK","2423.HK",
    "2588.HK","2600.HK","2602.HK","2607.HK","2611.HK","2618.HK","2666.HK","2727.HK","2869.HK","2877.HK",
    "2883.HK","2888.HK","3311.HK","3320.HK","3323.HK","3331.HK","3347.HK","3360.HK","3606.HK","3618.HK",
    "3668.HK","3692.HK","3759.HK","3800.HK","3808.HK","3868.HK","3888.HK","3898.HK","3900.HK","3908.HK",
    "3918.HK","3933.HK","3958.HK","3969.HK","3983.HK","6030.HK","6060.HK","6066.HK","6078.HK","6098.HK",
    "6110.HK","6185.HK","6186.HK","6618.HK","6660.HK","6682.HK","6699.HK","6808.HK","6818.HK","6823.HK",
    "6837.HK","6855.HK","6865.HK","6881.HK","6886.HK","9626.HK","9668.HK","9690.HK","9696.HK","9698.HK",
    "9863.HK","9866.HK","9896.HK","9901.HK","9922.HK","9926.HK","9959.HK","9969.HK","9987.HK"
]))


# ================= 輔助函數 =================
def is_hk_market_open(now_hk: datetime.datetime | None = None) -> bool:
    """判斷現時是否處於港股交易時段（週一至五 09:30 - 16:10 HKT）"""
    now_hk = now_hk or datetime.datetime.now(HK_TZ)
    if now_hk.weekday() >= 5:
        return False
    t = now_hk.time()
    return datetime.time(9, 30) <= t <= datetime.time(16, 10)


def extract_ticker_df(raw: pd.DataFrame, ticker: str, batch_len: int) -> pd.DataFrame:
    """安全抽取單隻股票 DataFrame"""
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            df = raw[ticker].copy()
        elif ticker in raw.columns.get_level_values(-1):
            df = raw.xs(ticker, axis=1, level=-1).copy()
        else:
            return pd.DataFrame()
    else:
        df = raw.copy() if batch_len == 1 else pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def calc_stock_metrics(
    df_d: pd.DataFrame,
    ticker: str,
    today_date: datetime.date,
    market_open: bool,
    exclude_intraday: bool,
    max_diff_50d: float,
    stop_loss_pct: float,
):
    required_cols = {"Open", "Close", "Volume"}
    if df_d.empty or not required_cols.issubset(df_d.columns):
        return None, "下載失敗或缺少必要欄位"

    df = df_d[["Open", "Close", "Volume"]].dropna().copy()
    df = df[(df["Open"] > 0) & (df["Close"] > 0)]
    if df.empty:
        return None, "無有效交易數據"

    df.index = pd.to_datetime(df.index).tz_localize(None)

    # 盤中防護：若設定排除未完成日線，移除當日未收市 K 線
    if market_open and exclude_intraday:
        if df.index[-1].date() == today_date:
            df = df.iloc[:-1]

    if len(df) < 255:
        return None, f"有效歷史數據不足（僅 {len(df)} 日，需至少 255 日）"

    c = df["Close"]
    ma50 = c.rolling(50).mean()
    ma150 = c.rolling(150).mean()
    ma200 = c.rolling(200).mean()
    ma200_prev = ma200.shift(22)
    min_52w = c.rolling(248).min()
    max_52w = c.rolling(248).max()

    score = pd.Series(
        np.where(c > ma150, 0.5, 0) +
        np.where(c > ma200, 0.5, 0) +
        np.where(ma150 > ma200, 1.0, 0) +
        np.where((ma200 - ma200_prev) > 0, 1.0, 0) +
        np.where(ma50 > ma150, 0.5, 0) +
        np.where(ma50 > ma200, 0.5, 0) +
        np.where(c > ma50, 1.0, 0) +
        np.where((c / min_52w) > 1.3, 1.0, 0) +
        np.where((c / max_52w) > 0.75, 1.0, 0),
        index=df.index,
    )

    diff_50d_series = (c - ma50) / ma50
    avg_turnover_raw = float((df["Close"] * df["Volume"]).tail(30).mean())

    latest_c = float(c.iloc[-1])
    diff_50d = float(diff_50d_series.iloc[-1])
    score_today = float(score.iloc[-1])
    score_yest = float(score.iloc[-2])
    score_prev2 = float(score.iloc[-3])

    # 計算連續滿 7 分有效數據日數
    streak = 0
    for s in reversed(score.values):
        if s == 7.0:
            streak += 1
        else:
            break

    # ================= 簡化持倉狀態機（無40日延遲、無大市鎖倉） =================
    n = len(df)
    is_holding = False
    entry_price = np.nan
    entry_date = None

    bought_today = False
    exited_today = False
    exit_reason = ""
    exit_entry_price = np.nan
    exit_entry_date = None

    scores_arr = score.values
    diffs_arr = diff_50d_series.values
    opens_arr = df["Open"].values
    closes_arr = df["Close"].values
    dates_idx = df.index

    for i in range(1, n):
        s_curr = scores_arr[i]
        s_prev = scores_arr[i - 1]
        diff_curr = diffs_arr[i]
        c_curr = closes_arr[i]

        if is_holding:
            is_sell_sig = (s_curr < 6.0 and s_prev < 6.0)
            is_sl_hit = (stop_loss_pct > 0) and (c_curr <= entry_price * (1.0 - stop_loss_pct))
            if is_sell_sig or is_sl_hit:
                if i == n - 1:
                    exited_today = True
                    exit_entry_price = entry_price
                    exit_entry_date = entry_date
                    if is_sl_hit and is_sell_sig:
                        exit_reason = f"🛑 止蝕(-{int(stop_loss_pct*100)}%) & 評分<6"
                    elif is_sl_hit:
                        exit_reason = f"🛑 硬性止蝕 (-{int(stop_loss_pct*100)}%)"
                    else:
                        exit_reason = "📉 評分連跌2日<6"
                is_holding = False
                entry_price = np.nan
                entry_date = None
        else:
            # 冇持倉 + 連續 2 日滿 7 分 + 乖離合格 -> 次日開市價買入
            if (
                s_curr == 7.0
                and s_prev == 7.0
                and pd.notna(diff_curr)
                and diff_curr <= max_diff_50d
            ):
                is_holding = True
                if i == n - 1:
                    bought_today = True
                    entry_price = np.nan
                    entry_date = None
                else:
                    entry_price = float(opens_arr[i + 1])
                    entry_date = dates_idx[i + 1]

    # ================= 整理顯示欄位 =================
    disp_entry_date = "—"
    disp_entry_price = np.nan
    disp_entry_diff_pct = np.nan
    disp_sl_price = np.nan
    holding_days = np.nan

    if bought_today:
        status = "🔥 今日首次買入"
        note = "✅ 連2日7分（待明日開市買入）"
        disp_entry_date = "待明日開市"
    elif is_holding:
        status = "📦 持倉中"
        note = "📦 持有中（勿重複買入）"
        disp_entry_date = entry_date.strftime("%Y-%m-%d") if entry_date is not None else "—"
        disp_entry_price = entry_price
        holding_days = int((dates_idx[-1] - entry_date).days) if entry_date is not None else np.nan
        if pd.notna(entry_price) and entry_price > 0:
            disp_entry_diff_pct = ((latest_c - entry_price) / entry_price) * 100.0
            if stop_loss_pct > 0:
                disp_sl_price = entry_price * (1.0 - stop_loss_pct)
    elif exited_today:
        status = "🛑 觸發賣出/止蝕"
        note = exit_reason
        disp_entry_date = exit_entry_date.strftime("%Y-%m-%d") if exit_entry_date is not None else "—"
        disp_entry_price = exit_entry_price
        holding_days = int((dates_idx[-1] - exit_entry_date).days) if exit_entry_date is not None else np.nan
        if pd.notna(exit_entry_price) and exit_entry_price > 0:
            disp_entry_diff_pct = ((latest_c - exit_entry_price) / exit_entry_price) * 100.0
    elif score_today == 7.0:
        if score_yest < 7.0:
            status = "👀 觀察名單"
            note = "👀 第1日7分（乖離過高）" if diff_50d > max_diff_50d else "👀 第1日7分（價位合適）"
        else:
            status = "🚀 強勢偏離"
            note = "🚀 連2日7分但乖離過高（未開倉）"
            # 冇持倉但連 2 日滿 7 分：回溯第 2 日滿 7 分之次日開市參考價
            if streak >= 2:
                idx_2nd = n - streak + 1
                if idx_2nd >= n - 1:
                    disp_entry_date = "待明日開市"
                else:
                    ref_px = float(opens_arr[idx_2nd + 1])
                    disp_entry_date = dates_idx[idx_2nd + 1].strftime("%Y-%m-%d")
                    disp_entry_price = ref_px
                    if ref_px > 0:
                        disp_entry_diff_pct = ((latest_c - ref_px) / ref_px) * 100.0
    else:
        status = "未符合"
        note = "—"

    return {
        "代號": ticker,
        "狀態": status,
        "備注": note,
        "前日評分": round(score_prev2, 1),
        "昨日評分": round(score_yest, 1),
        "最新評分": round(score_today, 1),
        "收市價": round(latest_c, 2),
        "買入日期": disp_entry_date,
        "買入價": round(disp_entry_price, 2) if pd.notna(disp_entry_price) else np.nan,
        "止蝕參考價": round(disp_sl_price, 2) if pd.notna(disp_sl_price) else np.nan,
        "現價較買入價 (%)": round(disp_entry_diff_pct, 2) if pd.notna(disp_entry_diff_pct) else np.nan,
        "已持股日數": holding_days,
        "連續7分日數": streak,
        "高於50天線 (%)": round(diff_50d * 100, 2),
        "30日估算均成交(億)": round(avg_turnover_raw / 1e8, 2),
        "最後數據日期": dates_idx[-1].strftime("%Y-%m-%d"),
        "_avg_turnover_raw": avg_turnover_raw,
        "_is_7pt": bool(score_today == 7.0),
        "_is_exited_today": exited_today,
    }, None


@st.cache_data(ttl=3600, show_spinner=False)
def run_daily_scan(
    max_diff_50d: float,
    stop_loss_pct: float,
    exclude_intraday: bool,
    cache_version: str = CACHE_VERSION,
):
    now_hk = datetime.datetime.now(HK_TZ)
    read_time_str = now_hk.strftime("%Y-%m-%d %H:%M:%S")
    today_date = now_hk.date()
    market_open = is_hk_market_open(now_hk)

    # 1) 下載 2800.HK 作大市參考（不阻攔買入）
    progress_bar = st.progress(0, text="正在下載 2800.HK 參考數據...")
    bench_info = {"ok": False, "close": np.nan, "ma200": np.nan, "diff_pct": np.nan, "date": "—"}
    try:
        raw_b = yf.download("2800.HK", period="2y", interval="1d", auto_adjust=AUTO_ADJUST, progress=False)
        df_b = extract_ticker_df(raw_b, "2800.HK", 1)
        if not df_b.empty and "Close" in df_b.columns:
            df_b = df_b[["Close"]].dropna()
            df_b.index = pd.to_datetime(df_b.index).tz_localize(None)
            if market_open and exclude_intraday and df_b.index[-1].date() == today_date:
                df_b = df_b.iloc[:-1]
            if len(df_b) >= 200:
                last_c = float(df_b["Close"].iloc[-1])
                last_ma = float(df_b["Close"].rolling(200).mean().iloc[-1])
                bench_info = {
                    "ok": bool(last_c > last_ma),
                    "close": round(last_c, 2),
                    "ma200": round(last_ma, 2),
                    "diff_pct": round((last_c - last_ma) / last_ma * 100.0, 2),
                    "date": df_b.index[-1].strftime("%Y-%m-%d"),
                }
    except Exception:
        pass

    # 2) 分批下載 359 隻參考名單
    results = []
    skipped = []
    total = len(HK_POOL_EXPANDED)

    for i in range(0, total, BATCH_SIZE):
        batch = HK_POOL_EXPANDED[i:i + BATCH_SIZE]
        done = min(i + BATCH_SIZE, total)
        progress_bar.progress(done / total, text=f"正在下載及計算進度：{done} / {total} 隻...")

        try:
            raw = yf.download(
                batch,
                period="2y",
                interval="1d",
                group_by="ticker",
                auto_adjust=AUTO_ADJUST,
                threads=True,
                progress=False,
            )
            for tk in batch:
                try:
                    df_tk = extract_ticker_df(raw, tk, len(batch))
                    res, err_reason = calc_stock_metrics(
                        df_tk,
                        tk,
                        today_date=today_date,
                        market_open=market_open,
                        exclude_intraday=exclude_intraday,
                        max_diff_50d=max_diff_50d,
                        stop_loss_pct=stop_loss_pct,
                    )
                    if res:
                        results.append(res)
                    else:
                        skipped.append({"代號": tk, "原因": err_reason})
                except Exception as e:
                    skipped.append({"代號": tk, "原因": f"處理異常：{e}"})
        except Exception as e:
            for tk in batch:
                skipped.append({"代號": tk, "原因": f"批次下載失敗：{e}"})

        if done < total:
            time.sleep(1.5)

    progress_bar.empty()

    res_df = pd.DataFrame(results)
    is_intraday_warning = market_open and (not exclude_intraday)

    if res_df.empty:
        return res_df, bench_info, 0, 0, 0.0, skipped, is_intraday_warning, read_time_str

    res_df = res_df.sort_values("_avg_turnover_raw", ascending=False).reset_index(drop=True)
    res_df["成交額排名"] = res_df.index + 1

    valid_count = len(res_df)
    pool_7pt_count = int(res_df["_is_7pt"].sum())
    pool_7pt_pct = round((pool_7pt_count / valid_count) * 100.0, 1) if valid_count > 0 else 0.0

    return res_df, bench_info, valid_count, pool_7pt_count, pool_7pt_pct, skipped, is_intraday_warning, read_time_str


# ================= 側邊欄設定 =================
with st.sidebar:
    st.header("⚙️ 篩選與風控設定")
    exclude_intraday = st.checkbox(
        "盤中自動排除未收市日線（建議開啟）",
        value=True,
        help="交易時段內移除當日未完成 K 線，確保以已完成收市價計算訊號。",
    )
    use_full_pool = st.checkbox("使用全底池（359隻）", value=True)
    top_n = st.number_input(
        "若不勾全底池，篩選成交額 Top N",
        min_value=20,
        max_value=360,
        value=100,
        step=10,
        disabled=use_full_pool,
    )
    max_diff_50d_pct = st.slider(
        "防高追上限：高於 50 天線 (%)",
        min_value=5,
        max_value=30,
        value=15,
        step=1,
    )
    stop_loss_pct_val = st.slider(
        "硬性止蝕上限 (%)（設 0 關閉）",
        min_value=0,
        max_value=25,
        value=12,
        step=1,
        help="收市價跌穿買入價指定百分比即觸發止蝕。",
    )

    if st.button("🔄 清除快取並重新掃描", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ================= 主網頁介面 =================
st.title("🇭🇰 港股 Stage 2 每日選股器（簡化版）")
st.caption(
    f"買入：冇持倉 ＋ 連2日滿7分 ＋ 高於50天線 ≤ {max_diff_50d_pct}%（次日開市價買入） ｜ "
    f"賣出：持倉中 ＋ 連跌2日 < 6分"
    + (f" 或 收市跌穿 -{stop_loss_pct_val}%" if stop_loss_pct_val > 0 else "")
)

(
    full_df,
    bench_info,
    valid_count,
    pool_7pt_count,
    pool_7pt_pct,
    skipped_records,
    is_intraday_warning,
    read_time_str,
) = run_daily_scan(
    max_diff_50d=max_diff_50d_pct / 100.0,
    stop_loss_pct=stop_loss_pct_val / 100.0,
    exclude_intraday=exclude_intraday,
    cache_version=CACHE_VERSION,
)

if full_df.empty:
    st.error("暫時無法獲取數據（可能觸發 Yahoo 暫時限流），請稍等 1 分鐘後再按側邊欄重新掃描。")
    st.stop()

if is_intraday_warning:
    st.warning("⚠️ 現為港股盤中未收市數據，價格及訊號可能隨時改變。")

view_df = full_df.copy() if use_full_pool else full_df.head(int(top_n)).copy()
scope_label = f"全底池 ({len(view_df)} 隻)" if use_full_pool else f"Top {len(view_df)}"
mode_date = view_df["最後數據日期"].mode()[0]

st.info(
    f"📅 最常見數據日期：**{mode_date}** ｜ 顯示範圍：**{scope_label}** ｜ "
    f"2800.HK：**{bench_info['close']}**（200天線 {bench_info['ma200']}，{bench_info['diff_pct']:+.2f}%，僅供參考不鎖倉） ｜ "
    f"全底池7分股：**{pool_7pt_pct:.1f}% ({pool_7pt_count}隻)** ｜ 讀取：{read_time_str} HKT"
)

# ================= 分類整理 =================
buy_new_df = view_df[view_df["狀態"] == "🔥 今日首次買入"].sort_values("高於50天線 (%)", ascending=True)
holding_df = view_df[view_df["狀態"] == "📦 持倉中"].sort_values(by=["現價較買入價 (%)"], ascending=False)
watch_df = view_df[view_df["狀態"] == "👀 觀察名單"].sort_values("高於50天線 (%)", ascending=True)
extended_df = view_df[view_df["狀態"] == "🚀 強勢偏離"].sort_values("連續7分日數", ascending=False)
exit_df = view_df[view_df["_is_exited_today"]].sort_values("現價較買入價 (%)", ascending=True)
all_7pt_df = view_df[view_df["_is_7pt"]].sort_values("成交額排名", ascending=True)

# 頂部指標卡
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🔥 今日首次買入", len(buy_new_df))
m2.metric("📦 持倉中", len(holding_df))
m3.metric("👀 觀察名單 (第1日)", len(watch_df))
m4.metric("🚀 強勢偏離 (未開倉)", len(extended_df))
m5.metric("🛑 今日賣出/止蝕", len(exit_df))

# 主分頁
tab1, tab2, tab3, tab4 = st.tabs([
    f"🔥 買入與持倉 ({len(buy_new_df)} 新買 / {len(holding_df)} 持倉)",
    f"👀 觀察與偏離 ({len(watch_df)} 觀察 / {len(extended_df)} 偏離)",
    f"🛑 賣出與止蝕訊號 ({len(exit_df)})",
    f"🌐 全部最新 7 分股 ({len(all_7pt_df)})",
])

buy_cols = ["成交額排名", "代號", "備注", "收市價", "高於50天線 (%)", "連續7分日數", "30日估算均成交(億)", "最後數據日期"]
hold_cols = [
    "成交額排名", "代號", "最新評分", "買入日期", "買入價", "收市價",
    "現價較買入價 (%)", "已持股日數", "止蝕參考價", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"
]
watch_cols = ["成交額排名", "代號", "備注", "收市價", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"]
ext_cols = [
    "成交額排名", "代號", "備注", "買入日期", "買入價", "收市價",
    "現價較買入價 (%)", "連續7分日數", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"
]
exit_cols = [
    "成交額排名", "代號", "備注", "昨日評分", "最新評分",
    "買入日期", "買入價", "收市價", "現價較買入價 (%)", "已持股日數", "最後數據日期"
]
all7_cols = [
    "成交額排名", "代號", "狀態", "備注", "買入日期", "買入價", "收市價",
    "現價較買入價 (%)", "已持股日數", "連續7分日數", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"
]

with tab1:
    sub_new, sub_hold = st.tabs([
        f"🔥 今日首次買入 ({len(buy_new_df)})",
        f"📦 持倉中 ({len(holding_df)})",
    ])
    with sub_new:
        st.caption(f"條件：冇持倉，今日剛滿連續 2 日 7 分且高於 50 天線 ≤ {max_diff_50d_pct}%，待明日開市買入。")
        if buy_new_df.empty:
            st.write("今日沒有新觸發嘅買入訊號。")
        else:
            st.dataframe(buy_new_df[buy_cols], use_container_width=True, hide_index=True)

    with sub_hold:
        st.caption("已開倉持倉股（含目前評分回落至 6.0 / 6.5 分之股票），已附上買入價、現價差 (%)、止蝕參考價及已持股日數。")
        if holding_df.empty:
            st.write("目前沒有持倉中股票。")
        else:
            st.dataframe(holding_df[hold_cols], use_container_width=True, hide_index=True)

with tab2:
    sub_w, sub_ext = st.tabs([
        f"👀 第 1 日滿 7 分 ({len(watch_df)})",
        f"🚀 強勢偏離・未開倉 ({len(extended_df)})",
    ])
    with sub_w:
        st.caption("目前冇持倉且今日第 1 日滿 7 分，明日維持 7 分兼乖離合格即觸發買入。")
        if watch_df.empty:
            st.write("今日沒有第 1 日滿 7 分嘅候選股。")
        else:
            st.dataframe(watch_df[watch_cols], use_container_width=True, hide_index=True)

    with sub_ext:
        st.caption(f"連續 ≥ 2 日滿 7 分但高於 50 天線超過 {max_diff_50d_pct}% 上限而未開倉，已附上第 2 日滿 7 分次日開市參考價對比。")
        if extended_df.empty:
            st.write("目前沒有強勢偏離股票。")
        else:
            st.dataframe(extended_df[ext_cols], use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"今日觸發賣出／止蝕：{len(exit_df)} 隻")
    if exit_df.empty:
        st.write("今日沒有觸發賣出或止蝕訊號嘅股票。")
    else:
        st.dataframe(exit_df[exit_cols], use_container_width=True, hide_index=True)

with tab4:
    st.subheader(f"全部最新 7 分股：{len(all_7pt_df)} 隻")
    if all_7pt_df.empty:
        st.write("目前沒有最新滿 7 分股票。")
    else:
        st.dataframe(all_7pt_df[all7_cols], use_container_width=True, hide_index=True)

# 匯出 CSV
export_df = view_df.drop(columns=["_avg_turnover_raw", "_is_7pt", "_is_exited_today"], errors="ignore")
st.download_button(
    label="⬇️ 匯出完整掃描結果 (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"hk_stage2_v11_{datetime.datetime.now(HK_TZ).strftime('%Y%m%d')}.csv",
    mime="text/csv",
)

with st.expander(f"📋 本次掃描被排除 / 下載失敗股票清單（{len(skipped_records)} 隻）"):
    if skipped_records:
        st.dataframe(pd.DataFrame(skipped_records), use_container_width=True, hide_index=True)
    else:
        st.write("名單內全部股票均成功下載並通過基本數據檢查。")
