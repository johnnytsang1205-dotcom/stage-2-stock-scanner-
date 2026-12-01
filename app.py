import datetime
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="港股 Stage 2 選股器・40日確認 + 2800大市開關", layout="wide")

# ================= 固定參數與底池 =================
HK_TZ = ZoneInfo("Asia/Hong_Kong")
BATCH_SIZE = 80
AUTO_ADJUST = True  # 鎖定經派息及拆股調整價格
POOL_LAST_UPDATED = "2026-11-26"
CACHE_VERSION = "v10"  # v10：為「冇持倉但連2日7分」股票補齊買入日期、買入價及現價差 (%)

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
    delay_days: int,
    stop_loss_pct: float,
    bench_above_200_series: pd.Series,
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

    # 對齊 2800.HK > MA200 狀態
    ma200_ok_arr = bench_above_200_series.reindex(df.index, method="ffill").fillna(True).values

    # 計算連續滿 7 分有效數據日數
    streak = 0
    for s in reversed(score.values):
        if s == 7.0:
            streak += 1
        else:
            break

    # ================= 狀態機（40日觀察確認 + -12%硬性止蝕） =================
    n = len(df)
    state = "IDLE"  # IDLE / WATCHING / HOLDING / SKIPPED
    v_price = np.nan
    v_date = None
    entry_price = np.nan
    entry_date = None

    new_watch_today = False
    confirmed_buy_today = False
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
        is_sell_sig = (s_curr < 6.0 and s_prev < 6.0)

        if state == "HOLDING":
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
                state = "IDLE"
                entry_price = np.nan
                entry_date = None

        elif state == "WATCHING":
            if is_sell_sig:
                state = "IDLE"
                v_price = np.nan
                v_date = None
            elif (dates_idx[i] - v_date).days >= delay_days:
                if c_curr > v_price:
                    state = "HOLDING"
                    if i == n - 1:
                        confirmed_buy_today = True
                        entry_price = np.nan
                        entry_date = None
                    else:
                        entry_price = float(opens_arr[i + 1])
                        entry_date = dates_idx[i + 1]
                else:
                    state = "SKIPPED"
                v_price = np.nan
                v_date = None

        elif state == "SKIPPED":
            if is_sell_sig:
                state = "IDLE"

        else:  # IDLE
            if (
                bool(ma200_ok_arr[i])
                and s_curr == 7.0
                and s_prev == 7.0
                and pd.notna(diff_curr)
                and diff_curr <= max_diff_50d
            ):
                if delay_days == 0:
                    state = "HOLDING"
                    if i == n - 1:
                        confirmed_buy_today = True
                        entry_price = np.nan
                        entry_date = None
                    else:
                        entry_price = float(opens_arr[i + 1])
                        entry_date = dates_idx[i + 1]
                else:
                    state = "WATCHING"
                    if i == n - 1:
                        new_watch_today = True
                        v_price = np.nan
                        v_date = None
                    else:
                        v_price = float(opens_arr[i + 1])
                        v_date = dates_idx[i + 1]

    # ================= 整理顯示欄位 =================
    disp_entry_date = "—"
    disp_entry_price = np.nan
    disp_entry_diff_pct = np.nan
    disp_sl_price = np.nan

    watch_start_date = "—"
    watch_init_price = np.nan
    watch_days_elapsed = np.nan
    watch_days_left = np.nan
    watch_return_pct = np.nan

    if confirmed_buy_today:
        status = "🔥 今日正式買入"
        note = f"✅ 滿{delay_days}日且有升幅（待明日開市買入）"
        disp_entry_date = "待明日開市"
    elif state == "HOLDING":
        status = "📦 持倉中"
        note = "📦 持有中（勿重複買入）"
        disp_entry_date = entry_date.strftime("%Y-%m-%d") if entry_date is not None else "—"
        disp_entry_price = entry_price
        if pd.notna(entry_price) and entry_price > 0:
            disp_entry_diff_pct = ((latest_c - entry_price) / entry_price) * 100.0
            disp_sl_price = entry_price * (1.0 - stop_loss_pct)
    elif exited_today:
        status = "🛑 觸發賣出/止蝕"
        note = exit_reason
        disp_entry_date = exit_entry_date.strftime("%Y-%m-%d") if exit_entry_date is not None else "—"
        disp_entry_price = exit_entry_price
        if pd.notna(exit_entry_price) and exit_entry_price > 0:
            disp_entry_diff_pct = ((latest_c - exit_entry_price) / exit_entry_price) * 100.0
    elif new_watch_today:
        status = "🆕 今日初訊號"
        note = f"🆕 剛觸發初訊號（明日開市起計{delay_days}日觀察）"
        watch_start_date = "待明日開市"
        watch_days_elapsed = 0
        watch_days_left = delay_days
        disp_entry_date = "待明日開市"
    elif state == "WATCHING":
        status = "⏳ 40日觀察中"
        watch_start_date = v_date.strftime("%Y-%m-%d") if v_date is not None else "—"
        watch_init_price = v_price
        watch_days_elapsed = int((dates_idx[-1] - v_date).days)
        watch_days_left = max(0, delay_days - watch_days_elapsed)
        if pd.notna(v_price) and v_price > 0:
            watch_return_pct = ((latest_c - v_price) / v_price) * 100.0
        note = f"⏳ 已觀察 {watch_days_elapsed}/{delay_days} 日（{'有升幅✅' if (pd.notna(watch_return_pct) and watch_return_pct > 0) else '暫未升⏳'}）"
        # 同步填入參考買入日期／股價／現價差
        disp_entry_date = watch_start_date
        disp_entry_price = watch_init_price
        disp_entry_diff_pct = watch_return_pct
    elif score_today == 7.0:
        status = "👀 7分未符合開倉"
        if not bool(ma200_ok_arr[-1]):
            note = "🔴 大市未企穩200天線"
        elif diff_50d > max_diff_50d:
            note = "🚀 乖離過高（未開倉）"
        else:
            note = "👀 第1日滿7分 / 今浪已跳過"

        # 冇持倉但連 2 日滿 7 分：回溯第 2 日滿 7 分之次日開市日期與股價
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

    is_not_holding_2d7 = (state != "HOLDING") and (not confirmed_buy_today) and (streak >= 2)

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
        "初訊號日期": watch_start_date,
        "初訊號價": round(watch_init_price, 2) if pd.notna(watch_init_price) else np.nan,
        "觀察期升跌 (%)": round(watch_return_pct, 2) if pd.notna(watch_return_pct) else np.nan,
        "已觀察日數": watch_days_elapsed,
        "剩餘日數": watch_days_left,
        "連續7分日數": streak,
        "高於50天線 (%)": round(diff_50d * 100, 2),
        "30日估算均成交(億)": round(avg_turnover_raw / 1e8, 2),
        "最後數據日期": dates_idx[-1].strftime("%Y-%m-%d"),
        "_avg_turnover_raw": avg_turnover_raw,
        "_is_7pt": bool(score_today == 7.0),
        "_is_exited_today": exited_today,
        "_is_not_holding_2d7": is_not_holding_2d7,
    }, None


@st.cache_data(ttl=3600, show_spinner=False)
def run_daily_scan(
    max_diff_50d: float,
    delay_days: int,
    stop_loss_pct: float,
    exclude_intraday: bool,
    cache_version: str = CACHE_VERSION,
):
    now_hk = datetime.datetime.now(HK_TZ)
    read_time_str = now_hk.strftime("%Y-%m-%d %H:%M:%S")
    today_date = now_hk.date()
    market_open = is_hk_market_open(now_hk)

    # 1) 先下載 2800.HK 計算大市 200 天線開關
    progress_bar = st.progress(0, text="正在下載 2800.HK 計算大市 200 天線開關...")
    bench_info = {"ok": False, "close": np.nan, "ma200": np.nan, "diff_pct": np.nan, "date": "—"}
    bench_above_200 = pd.Series(dtype=bool)

    try:
        raw_b = yf.download("2800.HK", period="2y", interval="1d", auto_adjust=AUTO_ADJUST, progress=False)
        df_b = extract_ticker_df(raw_b, "2800.HK", 1)
        if not df_b.empty and "Close" in df_b.columns:
            df_b = df_b[["Close"]].dropna()
            df_b.index = pd.to_datetime(df_b.index).tz_localize(None)
            if market_open and exclude_intraday and df_b.index[-1].date() == today_date:
                df_b = df_b.iloc[:-1]
            if len(df_b) >= 200:
                b_ma200 = df_b["Close"].rolling(200).mean()
                bench_above_200 = (df_b["Close"] > b_ma200)
                last_c = float(df_b["Close"].iloc[-1])
                last_ma = float(b_ma200.iloc[-1])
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
                        delay_days=delay_days,
                        stop_loss_pct=stop_loss_pct,
                        bench_above_200_series=bench_above_200,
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
    st.header("⚙️ 策略參數設定（10年回測最佳版）")
    exclude_intraday = st.checkbox(
        "盤中自動排除未收市日線（建議開啟）",
        value=True,
        help="交易時段內移除當日未完成 K 線，確保以已完成收市價計算訊號。",
    )
    use_full_pool = st.checkbox("使用全底池（推薦・10年回測最強）", value=True)
    top_n = st.number_input(
        "若不勾全底池，篩選成交額 Top N",
        min_value=20,
        max_value=360,
        value=100,
        step=10,
        disabled=use_full_pool,
    )
    delay_days = st.number_input(
        "買入確認觀察期（自然日）",
        min_value=0,
        max_value=90,
        value=40,
        step=5,
        help="初訊號出現後等滿 N 個自然日，未平倉且有升幅才正式買入（設 0 為即時買入）。",
    )
    stop_loss_pct_val = st.slider(
        "硬性止蝕上限 (%)",
        min_value=0,
        max_value=25,
        value=12,
        step=1,
        help="收市價跌穿買入價指定百分比即觸發止蝕（設 0 為關閉）。",
    )
    max_diff_50d_pct = st.slider(
        "初訊號防高追：高於 50 天線上限 (%)",
        min_value=5,
        max_value=30,
        value=15,
        step=1,
    )

    if st.button("🔄 清除快取並重新掃描", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ================= 主網頁介面 =================
st.title("🇭🇰 港股 Stage 2 選股器（40日確認・2800大市開關）")
st.caption(
    f"大市開關：2800.HK > 200天線 ｜ 初訊號：連2日滿7分＋高於50天線 ≤ {max_diff_50d_pct}% ｜ "
    f"正式買入：觀察滿 {int(delay_days)} 日且有升幅（次日開市） ｜ 賣出：連跌2日 < 6分 或 收市跌穿 -{stop_loss_pct_val}%"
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
    delay_days=int(delay_days),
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
    f"系統讀取時間：**{read_time_str} HKT** ｜ 資料來源：Yahoo Finance (`auto_adjust={AUTO_ADJUST}`)"
)

# ================= 🚦 大市開關：2800.HK > 200 天線 =================
st.subheader("🚦 大市開關（2800.HK 盈富基金 vs 200 天線）")
c1, c2, c3 = st.columns([1.2, 1, 2.3])

with c1:
    st.metric(
        label=f"2800.HK 收市價 ({bench_info['date']})",
        value=f"{bench_info['close']}" if pd.notna(bench_info["close"]) else "N/A",
        delta=f"距200天線 {bench_info['diff_pct']:+.2f}%" if pd.notna(bench_info["diff_pct"]) else None,
    )
with c2:
    st.metric(
        label="200 天線 / 7分股寬度參考",
        value=f"{bench_info['ma200']}" if pd.notna(bench_info["ma200"]) else "N/A",
        delta=f"全底池7分股 {pool_7pt_pct:.1f}% ({pool_7pt_count}隻)",
        delta_color="off",
    )
with c3:
    if bench_info["ok"]:
        st.success(
            f"🟢 **綠燈：大市企穩 200 天線以上（+{bench_info['diff_pct']:.2f}%）｜允許新訊號進入觀察期**\n\n"
            f"建議倉位紀律：等權重平注 **10%**（最多同時持倉 10 隻），滿 {int(delay_days)} 日有升幅才正式買入。"
        )
    else:
        st.error(
            f"🔴 **紅燈：大市跌穿 200 天線（{bench_info['diff_pct']:.2f}%）｜暫停新增初訊號觀察**\n\n"
            f"現有持倉及已進入觀察期之股票仍按原定紀律追蹤賣出／止蝕。"
        )

st.divider()

# ================= 分類整理 =================
buy_confirmed_df = view_df[view_df["狀態"] == "🔥 今日正式買入"].sort_values("高於50天線 (%)", ascending=True)
holding_df = view_df[view_df["狀態"] == "📦 持倉中"].sort_values(by=["現價較買入價 (%)"], ascending=False)
watching_df = view_df[view_df["狀態"] == "⏳ 40日觀察中"].sort_values(
    by=["已觀察日數", "觀察期升跌 (%)"], ascending=[False, False]
)
new_watch_df = view_df[view_df["狀態"] == "🆕 今日初訊號"].sort_values("高於50天線 (%)", ascending=True)
exit_df = view_df[view_df["_is_exited_today"]].sort_values("現價較買入價 (%)", ascending=True)
all_7pt_df = view_df[view_df["_is_7pt"]].sort_values("成交額排名", ascending=True)
not_holding_2d7_df = view_df[view_df["_is_not_holding_2d7"]].sort_values(
    by=["連續7分日數", "成交額排名"], ascending=[False, True]
)

# 頂部指標卡
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("🔥 今日正式買入", len(buy_confirmed_df), help=f"滿 {int(delay_days)} 日且有升幅，待明日開市買入")
m2.metric("⏳ 40日觀察中", len(watching_df), help="已觸發初訊號，正等待滿觀察日數")
m3.metric("📦 持倉中", len(holding_df), help="已正式開倉未平倉")
m4.metric("🛑 今日賣出/止蝕", len(exit_df), help=f"觸發連跌2日<6分 或 跌穿 -{stop_loss_pct_val}%")
m5.metric("🆕 今日初訊號", len(new_watch_df), help="今日剛連2日7分，明日開市起計觀察期")

# 主分頁
tab1, tab2, tab3, tab4 = st.tabs([
    f"🔥 正式買入 & 持倉 ({len(buy_confirmed_df)} 新買 / {len(holding_df)} 持倉)",
    f"⏳ 40日觀察進度 ({len(watching_df)} 觀察中 / {len(new_watch_df)} 新入)",
    f"🛑 賣出與止蝕訊號 ({len(exit_df)})",
    f"🌐 最新 7 分股總覽 ({len(all_7pt_df)})",
])

buy_cols = ["成交額排名", "代號", "備注", "收市價", "高於50天線 (%)", "連續7分日數", "30日估算均成交(億)", "最後數據日期"]
hold_cols = [
    "成交額排名", "代號", "最新評分", "買入日期", "買入價", "收市價",
    "現價較買入價 (%)", "止蝕參考價", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"
]
watch_cols = [
    "成交額排名", "代號", "已觀察日數", "剩餘日數", "初訊號日期", "初訊號價",
    "收市價", "觀察期升跌 (%)", "最新評分", "高於50天線 (%)", "最後數據日期"
]
exit_cols = [
    "成交額排名", "代號", "備注", "昨日評分", "最新評分",
    "買入日期", "買入價", "收市價", "現價較買入價 (%)", "最後數據日期"
]
all7_cols = [
    "成交額排名", "代號", "狀態", "備注", "買入日期", "買入價", "收市價",
    "現價較買入價 (%)", "連續7分日數", "高於50天線 (%)", "30日估算均成交(億)", "最後數據日期"
]

with tab1:
    sub_new, sub_hold = st.tabs([
        f"🔥 今日正式買入 ({len(buy_confirmed_df)})",
        f"📦 持倉中 ({len(holding_df)})",
    ])
    with sub_new:
        st.caption(f"條件：已撐過 {int(delay_days)} 日觀察期且現價高於初訊號價，明日開市執行 10% 平注買入（優先揀「高於50天線 (%)」較低者）。")
        if buy_confirmed_df.empty:
            st.write("今日沒有滿觀察期的新買入訊號。")
        else:
            st.dataframe(buy_confirmed_df[buy_cols], use_container_width=True, hide_index=True)

    with sub_hold:
        st.caption(f"已開倉持倉股。若收市價跌穿「止蝕參考價（-{stop_loss_pct_val}%）」或連跌 2 日 < 6 分即平倉。")
        if holding_df.empty:
            st.write("目前沒有持倉中股票。")
        else:
            st.dataframe(holding_df[hold_cols], use_container_width=True, hide_index=True)

with tab2:
    sub_w, sub_nw = st.tabs([
        f"⏳ 觀察進行中 ({len(watching_df)})",
        f"🆕 今日剛觸發初訊號 ({len(new_watch_df)})",
    ])
    with sub_w:
        st.caption("按「已觀察日數」由大至小排列，方便提早留意快將滿 40 日且有升幅嘅準買入股。")
        if watching_df.empty:
            st.write("目前沒有處於觀察期內嘅股票。")
        else:
            st.dataframe(watching_df[watch_cols], use_container_width=True, hide_index=True)

    with sub_nw:
        st.caption("今日收市剛符合「2800>MA200 + 連2日7分 + 乖離合格」，明日開市價將記錄為初訊號價並展開觀察期。")
        if new_watch_df.empty:
            st.write("今日沒有新增初訊號股票。")
        else:
            st.dataframe(new_watch_df[buy_cols], use_container_width=True, hide_index=True)

with tab3:
    st.subheader(f"今日觸發賣出／止蝕：{len(exit_df)} 隻")
    st.caption(f"包含「評分連跌 2 日 < 6.0」及「收市價跌穿買入價 -{stop_loss_pct_val}% 硬性止蝕」，明日開市平倉。")
    if exit_df.empty:
        st.write("今日沒有觸發賣出或止蝕訊號嘅股票。")
    else:
        st.dataframe(exit_df[exit_cols], use_container_width=True, hide_index=True)

with tab4:
    sub_all7, sub_nh2d = st.tabs([
        f"🌐 全部最新 7 分股 ({len(all_7pt_df)})",
        f"👀 冇持倉・連 2 日 7 分 ({len(not_holding_2d7_df)})",
    ])
    with sub_all7:
        st.caption("「買入日期／買入價」：持倉股顯示實際開倉價；冇持倉但連 2 日 7 分之股票顯示第 2 日滿 7 分之次日開市參考價。")
        if all_7pt_df.empty:
            st.write("目前沒有最新滿 7 分股票。")
        else:
            st.dataframe(all_7pt_df[all7_cols], use_container_width=True, hide_index=True)

    with sub_nh2d:
        st.caption("列出所有目前「冇持倉」但已連續 ≥ 2 日滿 7 分之股票，並附帶第 2 日滿 7 分次日開市參考買入價及現價差 (%)。")
        if not_holding_2d7_df.empty:
            st.write("目前沒有冇持倉且連 2 日滿 7 分嘅股票。")
        else:
            st.dataframe(not_holding_2d7_df[all7_cols], use_container_width=True, hide_index=True)

# 匯出 CSV
export_df = view_df.drop(
    columns=["_avg_turnover_raw", "_is_7pt", "_is_exited_today", "_is_not_holding_2d7"],
    errors="ignore",
)
st.download_button(
    label="⬇️ 匯出完整掃描結果 (CSV)",
    data=export_df.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"hk_stage2_v10_{datetime.datetime.now(HK_TZ).strftime('%Y%m%d')}.csv",
    mime="text/csv",
)

with st.expander(f"📋 本次掃描被排除 / 下載失敗股票清單（{len(skipped_records)} 隻）"):
    if skipped_records:
        st.dataframe(pd.DataFrame(skipped_records), use_container_width=True, hide_index=True)
    else:
        st.write("名單內全部股票均成功下載並通過基本數據檢查。")
