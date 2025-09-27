import os
import gc
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, timezone
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed


import os
import gc
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, timezone
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed



def design_n_save_factor(year, month, window_size, surviving_varieties, data_repo, save_path, dict_name, factor_list):

    eps = 1e-10

    def has_header(file_path: str) -> bool:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.lstrip("\ufeff").strip()
                if s:
                    return s.lower().startswith("open_time,")
        return False

    month_str = f"{year}-{month:02d}"
    # Filter valid varieties
    valid_varieties = []
    for variety in surviving_varieties:
        file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")
        if os.path.exists(file_path):
            valid_varieties.append(variety)
    valid_varieties = sorted(valid_varieties)
    print(f"✅ Found {len(valid_varieties)} valid varieties!")

    expected_cols = [
        "open_time","open","high","low","close","volume","close_time",
        "base_asset_vol","num_trades","taker_buy_vol","taker_buy_base_asset_vol","ignore"
    ]

    rolling_windows_cache = {}
    for variety in tqdm(valid_varieties, desc="Loading all data"):
        file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")

        hdr = has_header(file_path)
        # Read once with the right header mode
        df = pd.read_csv(file_path, header=0 if hdr else None, low_memory=False)

        # Ensure exactly 12 columns by position
        if df.shape[1] < len(expected_cols):
            print(f"⚠️ {file_path} has only {df.shape[1]} columns (< 12). Skipping.")
            continue
        if df.shape[1] > len(expected_cols):
            df = df.iloc[:, :len(expected_cols)]

        # Standardize names by position (keeps code below untouched)
        df.columns = expected_cols
        df["open_time"] = df["open_time"].astype("int64")
        df = df.sort_values("open_time", kind="mergesort").reset_index(drop=True)

        rolling_windows_cache[variety] = df






# def design_n_save_factor(year, month, window_size, surviving_varieties, data_repo, save_path, dict_name, factor_list):

#     eps = 1e-10

#     month_str = f"{year}-{month:02d}"
#     # Filter valid varieties
#     valid_varieties = []
#     for variety in surviving_varieties:
#         file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")
#         if os.path.exists(file_path):
#             valid_varieties.append(variety)
#     valid_varieties = sorted(valid_varieties)
#     print(f"✅ Found {len(valid_varieties)} valid varieties!")

#     rolling_windows_cache = {}
#     for variety in tqdm(valid_varieties, desc="Loading all data"):
#         file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")
#         df = pd.read_csv(file_path)
#         df.columns = [
#             "open_time","open","high","low","close","volume","close_time",
#             "base_asset_vol","num_trades","taker_buy_vol","taker_buy_base_asset_vol","ignore"
#         ]
#         df["open_time"] = df["open_time"].astype(int)
        # rolling_windows_cache[variety] = df

    # Time setup
    start_time = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
    if month == 12:
        end_time = datetime(year + 1, 1, 1, tzinfo=timezone.utc) - pd.Timedelta(seconds=1)
    else:
        end_time = datetime(year, month + 1, 1, tzinfo=timezone.utc) - pd.Timedelta(seconds=1)

    start_timestamp = int(start_time.timestamp() * 1000)
    final_timestamp = int(end_time.timestamp() * 1000)
    num_time_windows = (final_timestamp - start_timestamp - ((window_size - 1) * 60 * 1000)) // (60 * 1000)
    print(f"Start Time: {datetime.utcfromtimestamp(start_timestamp / 1000)}")
    print(f"End Time:   {datetime.utcfromtimestamp(final_timestamp   / 1000)}")

    # Divide points (first at window_size, then 4 evenly spaced)
    first_divide_t = window_size
    step = max(1, num_time_windows // 4)
    divide_t_points = [first_divide_t] + [step * i for i in range(1, 5)]
    current_universe = set()

    factors_dict = {}

    for t in tqdm(range(num_time_windows), desc="Processing rolling windows", leave=False):
        current_start = start_timestamp + t * 60 * 1000
        current_end   = current_start + ((window_size - 1) * 60 * 1000)

        # Update filtering universe
        if t in divide_t_points:
            volume_list = []
            divide_ts = current_end
            window_start = divide_ts - (window_size - 1) * 60 * 1000
            window_end   = divide_ts

            for variety, df in rolling_windows_cache.items():
                window_df = df[(df["open_time"] >= window_start) & (df["open_time"] <= window_end)]
                if len(window_df) == window_size:
                    total_vol = float(window_df["volume"].astype(float).sum())
                    volume_list.append((variety, total_vol))

            top_100 = sorted(volume_list, key=lambda x: x[1], reverse=True)[:100]
            current_universe = {v for v, _ in top_100}
            print(f"🔄 Universe updated at t={t}, size={len(current_universe)}")

        for variety, variety_df in rolling_windows_cache.items():
            if variety not in current_universe:
                continue

            window_df = variety_df[(variety_df["open_time"] >= current_start) &
                                   (variety_df["open_time"] <= current_end)]
            if len(window_df) != window_size:
                continue

            # T0 is one minute after the window's last open_time
            T0_time = int(window_df.iloc[-1]["open_time"]) + (1 * 60 * 1000)

            # ---------- shared intermediaries ----------
            open_prices  = window_df["open"].astype(float).values
            high_prices  = window_df["high"].astype(float).values
            low_prices   = window_df["low"].astype(float).values
            close_prices = window_df["close"].astype(float).values
            volumes      = window_df["volume"].astype(float).values

            total_volume = float(np.nansum(volumes))
            num_trades_sum = float(window_df["num_trades"].astype(float).sum())
            taker_buy_volume_sum = float(window_df["taker_buy_vol"].astype(float).sum())

            close_start = float(close_prices[0])
            close_end   = float(close_prices[-1])
            price_mean  = float(np.nanmean(close_prices))
            log_returns = np.log(close_prices[1:] / close_prices[:-1]) if len(close_prices) > 1 else np.array([])

            # handy scalars (last/prev)
            open_last   = float(open_prices[-1])
            high_last   = float(high_prices[-1])
            low_last    = float(low_prices[-1])
            close_last  = close_end
            prev_close  = float(close_prices[-2]) if len(close_prices) > 1 else np.nan
            prev_vol    = float(volumes[-2]) if len(volumes) > 1 else np.nan
            taker_buy_last = float(window_df["taker_buy_vol"].astype(float).iloc[-1]) if "taker_buy_vol" in window_df.columns else np.nan
            base_asset_last = float(window_df["base_asset_vol"].astype(float).iloc[-1]) if "base_asset_vol" in window_df.columns else np.nan
            num_trades_last = float(window_df["num_trades"].astype(float).iloc[-1]) if "num_trades" in window_df.columns else np.nan

            factor_values = {}

            # ================= existing 20 factors =================
            if 'momentum' in factor_list:
                factor_values['momentum'] = (close_end - close_start) / (close_start + eps) if close_start > 0 else np.nan

            if 'volatility' in factor_list:
                factor_values['volatility'] = float(np.std(log_returns)) if log_returns.size > 0 else np.nan

            if 'OFI' in factor_list:
                factor_values['OFI'] = (2.0 * taker_buy_volume_sum) - total_volume

            if 'liquidity' in factor_list:
                factor_values['liquidity'] = total_volume / (num_trades_sum + eps) if num_trades_sum > 0 else np.nan

            if 'range_expansion' in factor_list:
                high_max = float(np.nanmax(high_prices))
                low_min  = float(np.nanmin(low_prices))
                factor_values['range_expansion'] = (high_max - low_min) / (low_min + eps) if low_min > 0 else np.nan

            if 'vwap_deviation' in factor_list or 'weighted_vwap_dev' in factor_list:
                VWAP = float(np.nansum(close_prices * volumes) / (total_volume + eps)) if total_volume > 0 else np.nan

            if 'vwap_deviation' in factor_list:
                factor_values['vwap_deviation'] = (close_end - VWAP) / (VWAP + eps) if not np.isnan(VWAP) else np.nan

            if 'trade_intensity' in factor_list:
                factor_values['trade_intensity'] = num_trades_sum / (window_size + eps) if window_size > 0 else np.nan

            if 'market_pressure' in factor_list:
                factor_values['market_pressure'] = taker_buy_volume_sum / (total_volume + eps) if total_volume > 0 else np.nan

            if 'rolling_skewness' in factor_list:
                if log_returns.size > 2 and np.std(log_returns) > 0:
                    z = (log_returns - np.mean(log_returns)) / np.std(log_returns)
                    factor_values['rolling_skewness'] = float(np.mean(z ** 3))
                else:
                    factor_values['rolling_skewness'] = np.nan

            if 'bid_ask_imbalance' in factor_list:
                taker_sell_volume = total_volume - taker_buy_volume_sum
                factor_values['bid_ask_imbalance'] = (taker_buy_volume_sum - taker_sell_volume) / (total_volume + eps) if total_volume > 0 else np.nan

            if 'TSI' in factor_list:
                factor_values['TSI'] = (np.mean(log_returns) / (np.std(log_returns) + eps)) if log_returns.size > 2 else np.nan

            if 'RSI' in factor_list:
                gains = np.maximum(log_returns, 0.0)
                losses = -np.minimum(log_returns, 0.0)
                avg_gain = float(np.mean(gains)) if gains.size > 0 else np.nan
                avg_loss = float(np.mean(losses)) if losses.size > 0 else np.nan
                factor_values['RSI'] = 100.0 - (100.0 / (1.0 + (avg_gain / (avg_loss + eps)))) if not np.isnan(avg_gain) and not np.isnan(avg_loss) else np.nan

            if 'ATR' in factor_list:
                factor_values['ATR'] = float(np.mean(high_prices - low_prices))

            if 'ROC' in factor_list:
                factor_values['ROC'] = ((close_end - close_start) / (close_start + eps)) * 100.0 if close_start > 0 else np.nan

            if 'mean_reversion' in factor_list:
                factor_values['mean_reversion'] = (close_end - price_mean) / (price_mean + eps) if not np.isnan(price_mean) else np.nan

            if 'rolling_kurtosis' in factor_list:
                if log_returns.size > 2 and np.std(log_returns) > 0:
                    z = (log_returns - np.mean(log_returns)) / np.std(log_returns)
                    factor_values['rolling_kurtosis'] = float(np.mean(z ** 4))
                else:
                    factor_values['rolling_kurtosis'] = np.nan

            if 'z_score' in factor_list:
                factor_values['z_score'] = (close_end - price_mean) / (np.std(close_prices) + eps) if not np.isnan(price_mean) else np.nan

            if 'weighted_vwap_dev' in factor_list:
                vwap_dev_tmp = (close_end - VWAP) / (VWAP + eps) if not np.isnan(VWAP) else np.nan
                momentum_tmp = (close_end - close_start) / (close_start + eps) if close_start > 0 else np.nan
                wvd = vwap_dev_tmp * momentum_tmp if (not np.isnan(vwap_dev_tmp) and not np.isnan(momentum_tmp)) else np.nan
                factor_values['weighted_vwap_dev'] = float(wvd) if not np.isnan(wvd) else np.nan

            if 'PVT' in factor_list:
                if len(close_prices) > 1:
                    pvt = np.cumsum((close_prices[1:] - close_prices[:-1]) / (close_prices[:-1] + eps) * volumes[1:])
                    factor_values['PVT'] = float(pvt[-1])
                else:
                    factor_values['PVT'] = np.nan

            if 'BBW' in factor_list:
                std_close = float(np.std(close_prices))
                upper_band = price_mean + 2 * std_close
                lower_band = price_mean - 2 * std_close
                factor_values['BBW'] = (upper_band - lower_band) / (price_mean + eps) if not np.isnan(price_mean) else np.nan

            # ================= new alphas (01–40) =================

            # ---- 1. BASIC PRICE SHIFTS ----
            if 'alpha_01' in factor_list:
                factor_values['alpha_01'] = (np.log(close_last + eps) - np.log(close_start + eps)) if close_start > 0 else np.nan

            if 'alpha_02' in factor_list:
                alpha_02 = (open_last - prev_close) / (prev_close + eps) if not np.isnan(prev_close) else np.nan
                factor_values['alpha_02'] = alpha_02

            if 'alpha_03' in factor_list:
                hl_range = (high_last - low_last)
                factor_values['alpha_03'] = (close_last - low_last) / (hl_range + eps) if len(window_df) > 0 else np.nan

            if 'alpha_04' in factor_list:
                hl_range = (high_last - low_last)
                factor_values['alpha_04'] = (open_last - low_last) / (hl_range + eps) if len(window_df) > 0 else np.nan

            if 'alpha_05' in factor_list:
                factor_values['alpha_05'] = (high_last - low_last) / (close_last + eps) if len(window_df) > 0 else np.nan

            if 'alpha_06' in factor_list:
                factor_values['alpha_06'] = abs(open_last - close_last) / (close_last + eps) if len(window_df) > 0 else np.nan

            # ---- 2. CANDLESTICK ----
            if 'alpha_07' in factor_list:
                upper_shadow = high_last - max(open_last, close_last)
                lower_shadow = min(open_last, close_last) - low_last
                factor_values['alpha_07'] = (upper_shadow - lower_shadow) / (close_last + eps) if len(window_df) > 0 else np.nan

            if 'alpha_08' in factor_list:
                upper_shadow = high_last - max(open_last, close_last)
                lower_shadow = min(open_last, close_last) - low_last
                body_size   = abs(close_last - open_last)
                factor_values['alpha_08'] = (upper_shadow + lower_shadow) / (body_size + eps) if len(window_df) > 0 else np.nan

            if 'alpha_09' in factor_list:
                body_size    = abs(close_last - open_last)
                candle_range = high_last - low_last
                factor_values['alpha_09'] = 1 if candle_range > 0 and body_size < 0.1 * candle_range else 0

            if 'alpha_10' in factor_list:
                upper_shadow = high_last - max(open_last, close_last)
                lower_shadow = min(open_last, close_last) - low_last
                body_size    = abs(close_last - open_last)
                factor_values['alpha_10'] = 1 if (lower_shadow > 2 * body_size) and (upper_shadow < 0.5 * body_size) else 0

            # ---- 3. VOLATILITY ----
            if 'alpha_11' in factor_list:
                if len(window_df) >= 20:
                    log_ret = np.log(window_df['close'].astype(float)).diff()
                    factor_values['alpha_11'] = float(log_ret.tail(20).std())
                else:
                    factor_values['alpha_11'] = np.nan

            if 'alpha_12' in factor_list:
                if len(window_df) >= 20:
                    log_ret = np.log(window_df['close'].astype(float)).diff()
                    vol_5  = float(log_ret.rolling(5).std().iloc[-1])
                    vol_20 = float(log_ret.rolling(20).std().iloc[-1])
                    factor_values['alpha_12'] = vol_5 / (vol_20 + eps)
                else:
                    factor_values['alpha_12'] = np.nan

            # ---- 4. MOMENTUM ----
            if 'alpha_13' in factor_list:
                factor_values['alpha_13'] = (close_last / (window_df['close'].astype(float).iloc[-3] + eps) - 1) if len(window_df) >= 3 else np.nan
            if 'alpha_14' in factor_list:
                factor_values['alpha_14'] = (close_last / (window_df['close'].astype(float).iloc[-5] + eps) - 1) if len(window_df) >= 5 else np.nan
            if 'alpha_15' in factor_list:
                factor_values['alpha_15'] = (close_last / (window_df['close'].astype(float).iloc[-10] + eps) - 1) if len(window_df) >= 10 else np.nan
            if 'alpha_16' in factor_list:
                factor_values['alpha_16'] = (close_last / (window_df['close'].astype(float).iloc[-15] + eps) - 1) if len(window_df) >= 15 else np.nan
            if 'alpha_17' in factor_list:
                factor_values['alpha_17'] = (close_last / (window_df['close'].astype(float).iloc[-20] + eps) - 1) if len(window_df) >= 20 else np.nan

            # ---- 5. VOLUME ----
            if 'alpha_18' in factor_list:
                factor_values['alpha_18'] = (volumes[-1] / (prev_vol + eps) - 1) if not np.isnan(prev_vol) else np.nan

            if 'alpha_19' in factor_list:
                if len(window_df) >= 5:
                    ma5 = float(window_df['volume'].astype(float).rolling(5).mean().iloc[-1])
                    factor_values['alpha_19'] = volumes[-1] / (ma5 + eps)
                else:
                    factor_values['alpha_19'] = np.nan

            # ---- 6. ORDER FLOW ----
            if 'alpha_20' in factor_list:
                factor_values['alpha_20'] = taker_buy_last / (volumes[-1] + eps) if len(window_df) > 0 else np.nan

            if 'alpha_21' in factor_list:
                if len(window_df) >= 5:
                    buy_sum = float(window_df['taker_buy_vol'].astype(float).rolling(5).sum().iloc[-1])
                    vol_sum = float(window_df['volume'].astype(float).rolling(5).sum().iloc[-1])
                    factor_values['alpha_21'] = buy_sum / (vol_sum + eps)
                else:
                    factor_values['alpha_21'] = np.nan

            # ---- 7. TECHNICAL INDICATORS ----
            if 'alpha_22' in factor_list:
                if len(window_df) >= 7:
                    delta = window_df['close'].astype(float).diff()
                    gain = delta.where(delta > 0, 0.0)
                    loss = -delta.where(delta < 0, 0.0)
                    rs = float(gain.rolling(7).mean().iloc[-1]) / (float(loss.rolling(7).mean().iloc[-1]) + eps)
                    factor_values['alpha_22'] = 100.0 - (100.0 / (1.0 + rs))
                else:
                    factor_values['alpha_22'] = np.nan

            if 'alpha_23' in factor_list:
                if len(window_df) >= 14:
                    delta = window_df['close'].astype(float).diff()
                    gain = delta.where(delta > 0, 0.0)
                    loss = -delta.where(delta < 0, 0.0)
                    rs = float(gain.rolling(14).mean().iloc[-1]) / (float(loss.rolling(14).mean().iloc[-1]) + eps)
                    factor_values['alpha_23'] = 100.0 - (100.0 / (1.0 + rs))
                else:
                    factor_values['alpha_23'] = np.nan

            if 'alpha_24' in factor_list:
                if len(window_df) >= 26:
                    ema12 = float(window_df['close'].astype(float).ewm(span=12, adjust=False).mean().iloc[-1])
                    ema26 = float(window_df['close'].astype(float).ewm(span=26, adjust=False).mean().iloc[-1])
                    factor_values['alpha_24'] = ema12 - ema26
                else:
                    factor_values['alpha_24'] = np.nan

            if 'alpha_25' in factor_list:
                if len(window_df) >= 20:
                    ma20  = float(window_df['close'].astype(float).rolling(20).mean().iloc[-1])
                    std20 = float(window_df['close'].astype(float).rolling(20).std().iloc[-1])
                    factor_values['alpha_25'] = (4.0 * std20) / (ma20 + eps)
                else:
                    factor_values['alpha_25'] = np.nan

            if 'alpha_26' in factor_list:
                if len(window_df) >= 14:
                    high14 = float(window_df['high'].astype(float).rolling(14).max().iloc[-1])
                    low14  = float(window_df['low'].astype(float).rolling(14).min().iloc[-1])
                    factor_values['alpha_26'] = (high14 - close_last) / (high14 - low14 + eps) * -100.0
                else:
                    factor_values['alpha_26'] = np.nan

            # ---- 8. RISK ----
            if 'alpha_27' in factor_list:
                if len(window_df) >= 20:
                    returns = window_df['close'].astype(float).pct_change()
                    factor_values['alpha_27'] = float(returns.rolling(20).skew().iloc[-1])
                else:
                    factor_values['alpha_27'] = np.nan

            if 'alpha_28' in factor_list:
                if len(window_df) >= 20:
                    returns = window_df['close'].astype(float).pct_change()
                    factor_values['alpha_28'] = float(returns.rolling(20).kurt().iloc[-1])
                else:
                    factor_values['alpha_28'] = np.nan

            if 'alpha_29' in factor_list:
                if len(window_df) >= 20:
                    returns = window_df['close'].astype(float).pct_change()
                    factor_values['alpha_29'] = float((returns < 0).rolling(20).sum().iloc[-1]) / 20.0
                else:
                    factor_values['alpha_29'] = np.nan

            if 'alpha_30' in factor_list:
                if len(window_df) >= 20:
                    cl = window_df['close'].astype(float).tail(20).values
                    roll_max = np.maximum.accumulate(cl)
                    dd = cl / (roll_max + eps) - 1.0
                    factor_values['alpha_30'] = float(dd.min())
                else:
                    factor_values['alpha_30'] = np.nan

            # ---- 9. TIME SERIES FEATURES ----
            if 'alpha_31' in factor_list:
                if len(window_df) >= 11:  # need >=11 closes -> 10 diffs
                    log_ret = np.log(window_df['close'].astype(float)).diff()
                    std10  = float(log_ret.rolling(10).std().iloc[-1])
                    mean10 = float(log_ret.rolling(10).mean().iloc[-1])
                    factor_values['alpha_31'] = std10 / (abs(mean10) + eps)
                else:
                    factor_values['alpha_31'] = np.nan

            if 'alpha_32' in factor_list:
                if len(window_df) >= 11:
                    vol_change = window_df['volume'].astype(float).pct_change()
                    std10  = float(vol_change.rolling(10).std().iloc[-1])
                    mean10 = float(vol_change.rolling(10).mean().iloc[-1])
                    factor_values['alpha_32'] = std10 / (abs(mean10) + eps)
                else:
                    factor_values['alpha_32'] = np.nan

            if 'alpha_33' in factor_list:
                # needs at least 30 bars to compare MA20 with its value 10 bars ago
                if len(window_df) >= 30:
                    ma20_now  = float(window_df['close'].astype(float).rolling(20).mean().iloc[-1])
                    ma20_prev = float(window_df['close'].astype(float).rolling(20).mean().shift(10).iloc[-1])
                    std20     = float(window_df['close'].astype(float).rolling(20).std().iloc[-1])
                    factor_values['alpha_33'] = abs(ma20_now - ma20_prev) / (std20 + eps)
                else:
                    factor_values['alpha_33'] = np.nan

            if 'alpha_34' in factor_list:
                if len(window_df) >= 21:
                    vol20 = float(np.log(window_df['close'].astype(float)).diff().rolling(20).std().iloc[-1])
                    mom20 = float(window_df['close'].astype(float).iloc[-1] / (window_df['close'].astype(float).iloc[-20] + eps) - 1.0)
                    factor_values['alpha_34'] = 1.0 - (vol20 / (abs(mom20) + eps))
                else:
                    factor_values['alpha_34'] = np.nan

            # ---- 10. TRADE SIZE ----
            if 'alpha_35' in factor_list:
                factor_values['alpha_35'] = volumes[-1] / (num_trades_last + eps) if len(window_df) > 0 else np.nan

            if 'alpha_36' in factor_list:
                if len(window_df) >= 20:
                    nt_ma20 = float(window_df['num_trades'].astype(float).rolling(20).mean().iloc[-1])
                    factor_values['alpha_36'] = num_trades_last / (nt_ma20 + eps)
                else:
                    factor_values['alpha_36'] = np.nan

            if 'alpha_37' in factor_list:
                if len(window_df) >= 20:
                    avg_size = window_df['volume'].astype(float) / (window_df['num_trades'].astype(float) + eps)
                    thr = float(avg_size.rolling(20).quantile(0.8).iloc[-1])
                    factor_values['alpha_37'] = 1 if float(avg_size.iloc[-1]) > thr else 0
                else:
                    factor_values['alpha_37'] = np.nan

            # ---- 11. ASSET VOLUME ----
            if 'alpha_38' in factor_list:
                factor_values['alpha_38'] = base_asset_last / (volumes[-1] + eps) if len(window_df) > 0 else np.nan

            # ---- 12. ORDER FLOW EXTENSIONS ----
            if 'alpha_39' in factor_list:
                if len(window_df) > 1:
                    prev_ratio = float(window_df['taker_buy_vol'].astype(float).iloc[-2]) / (float(window_df['volume'].astype(float).iloc[-2]) + eps)
                    curr_ratio = float(window_df['taker_buy_vol'].astype(float).iloc[-1]) / (float(window_df['volume'].astype(float).iloc[-1]) + eps)
                    factor_values['alpha_39'] = curr_ratio - prev_ratio
                else:
                    factor_values['alpha_39'] = np.nan

            if 'alpha_40' in factor_list:
                if len(window_df) >= 10:
                    corr = window_df['taker_buy_vol'].astype(float).rolling(10).corr(window_df['close'].astype(float)).iloc[-1]
                    factor_values['alpha_40'] = float(corr) if pd.notnull(corr) else np.nan
                else:
                    factor_values['alpha_40'] = np.nan

            # store
            factors_dict[(T0_time, variety)] = factor_values

    # Save results
    filename = f"{year}_{month:02d}_{dict_name}.pkl"
    full_path = os.path.join(save_path, filename)
    with open(full_path, "wb") as f:
        pickle.dump(factors_dict, f)
    print(f"✅ Saved factors_dict to {full_path}")

from multiprocessing import Pool, cpu_count
from functools import partial

def design_and_save_single_month(year, month, window_size, data_repo, save_path, dict_name, factor_list,surviving_varieties_path):
    # surviving_varieties = pickle.load(open(SURVIVING_VARIETIES_PATH, "rb"))
    surviving_varieties = pickle.load(open(surviving_varieties_path, "rb"))
    design_n_save_factor(year, month, window_size, surviving_varieties,
                         data_repo, save_path, dict_name, factor_list)
    return f"✅ Finished {year}-{month:02d}"

def parallel_design_all_months(
    year,
    window_size,
    data_repo,
    save_path,
    dict_name,
    surviving_varieties_path,
    months_to_run=None,
    num_processes=None,
    factor_list = []
):
    if months_to_run is None:
        months_to_run = list(range(1, 13))

    if num_processes is None:
        import os
        num_processes = min(len(months_to_run), os.cpu_count())

    print(f"🚀 Launching parallel factor generation with {num_processes} processes...")

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [
            executor.submit(design_and_save_single_month, year, month, window_size, data_repo, save_path, dict_name,factor_list,surviving_varieties_path)
            for month in months_to_run
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Monthly Progress"):
            try:
                result = future.result()
                print(result)
            except Exception as e:
                print(f"❌ Error: {e}")

    print("✅ All months processed.")


