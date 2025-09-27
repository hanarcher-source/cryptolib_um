import pickle
import os
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm
from matplotlib.backends.backend_pdf import PdfPages
from textwrap import fill

def run_variety_pnl_backtest_no_carry(
    factor_dict,
    close_price_dict,
    direction="max",
    top_bottom_pct=0.3,
    transaction_fee_pct=0.001,
    factor_name="",
    trade_interval=1,
    inference_interval=30,
    short_exposure=1.0,
    initial_cash=1.0,
    verbose=False,
    save_files=False,
    base_save_dir='...',
    pdf_pages=None   # <--- NEW: optional PDF to dump plots
):


    timestamps = sorted(factor_dict.keys())[::trade_interval]

    positions = {}  # reset every step
    last_known_prices = {}
    step_returns = []
    return_timestamps = []
    fee_last_step = 0.0
    long_exit_turnover_list = []
    short_exit_turnover_list = []
    long_varieties_each_step = []
    short_varieties_each_step = []
    positions_history = {}   # <--- NEW: store snapshot at each step

    for i in tqdm(range(1, len(timestamps)), desc="PnL Backtest (No Carry)"):
        t_prev = timestamps[i - 1]
        t_now = timestamps[i]

        # 1) Compute PnL from previous positions
        total_pnl = 0.0
        for v, pos in positions.items():
            if (t_now, v) not in close_price_dict or (t_prev, v) not in close_price_dict:
                continue
            price_prev = close_price_dict[(t_prev, v)]
            price_now  = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = pos["shares"]

            if pos["type"] == "long":
                pnl = (price_now - price_prev) * shares
            else:  # short
                pnl = (price_prev - price_now) * shares

            total_pnl += pnl

        net_return = (total_pnl - fee_last_step) / initial_cash
        step_returns.append(net_return)
        return_timestamps.append(t_now)

        if verbose:
            print(f"[{datetime.utcfromtimestamp(t_now / 1000).strftime('%Y-%m-%d %H:%M')}] Net Return: {net_return:.4f}")

        # 2) Create new positions from scratch
        new_positions = {}
        fee_this_step = 0.0
        snapshot = [(v, val) for v, val in factor_dict[t_now].items() if not np.isnan(val)]
        if not snapshot:
            positions = {}
            fee_last_step = 0.0
            positions_history[t_now] = {}   # empty snapshot
            continue

        df = pd.DataFrame(snapshot, columns=["variety", "factor"])
        if direction == "min":
            df["factor"] = -df["factor"]

        df = df.sort_values("factor")
        df["rank"] = df["factor"].rank(method="first")
        bottom_threshold = df["rank"].quantile(top_bottom_pct)
        top_threshold    = df["rank"].quantile(1 - top_bottom_pct)

        top_varieties    = set(df[df["rank"] >= top_threshold]["variety"])
        bottom_varieties = set(df[df["rank"] <= bottom_threshold]["variety"])
        all_targets      = top_varieties.union(bottom_varieties)

        capital_per_position = initial_cash / len(all_targets) if all_targets else 0

        for v in all_targets:
            if (t_now, v) not in close_price_dict:
                continue
            price_now = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = int(capital_per_position / (price_now * (1 + transaction_fee_pct)))
            if shares > 0:
                entry_fee = shares * price_now * transaction_fee_pct
                fee_this_step += entry_fee
                pos_type = "long" if v in top_varieties else "short"
                new_positions[v] = {
                    "shares": shares,
                    "entry_price": price_now,
                    "type": pos_type
                }

        # Log holdings
        curr_long_positions  = {v: pos for v, pos in new_positions.items() if pos["type"] == "long"}
        curr_short_positions = {v: pos for v, pos in new_positions.items() if pos["type"] == "short"}
        long_varieties_each_step.append(list(curr_long_positions.keys()))
        short_varieties_each_step.append(list(curr_short_positions.keys()))
        long_exit_turnover_list.append(0.0)
        short_exit_turnover_list.append(0.0)

        # 3) Save snapshot & update
        positions = new_positions
        fee_last_step = fee_this_step
        positions_history[t_now] = new_positions.copy()   # <--- NEW

    # 4) Plot cumulative returns
    cum_returns = np.cumsum(step_returns)
    fig, ax = plt.subplots(figsize=(10, 5))   # <-- define fig explicitly
    eps = 1e-8
    sharpe_ratio_annualized = (
        np.array(step_returns).mean() / (np.array(step_returns).std() + eps)
    ) * np.sqrt(365 * (1440 / trade_interval))

    ax.plot([datetime.utcfromtimestamp(ts / 1000) for ts in return_timestamps], cum_returns)
    sharpe_str = f"Sharpe (annualized): {sharpe_ratio_annualized:.2f}"
    ax.legend(title=sharpe_str, loc="best")

    clean_factor_name = factor_name.strip().replace(" ", "_")
    plot_title = f"{clean_factor_name} | Top/Bottom: {top_bottom_pct}, Fee: {transaction_fee_pct}, Interval: {trade_interval}, Inference Interval: {inference_interval}"
    
    full_title = f"No-Carry PnL Backtest — {plot_title}"

    # wrap to avoid truncation, and use a smaller font
    ax.set_title(fill(full_title, width=90), fontsize=10)
    # ax.set_title(f"No-Carry PnL Backtest — {plot_title}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative Return (sum of per-step returns)")
    ax.grid(True)

    plt.tight_layout()

    if save_files:
        save_subdir = os.path.join(base_save_dir, clean_factor_name)
        os.makedirs(save_subdir, exist_ok=True)
        filename_core = f"{top_bottom_pct}_{transaction_fee_pct}_{clean_factor_name}_{trade_interval}"
        fig.savefig(os.path.join(save_subdir, filename_core + ".png"))

    # append this figure as a page in the shared PDF (if provided)
    if pdf_pages is not None:
        pdf_pages.savefig(fig)

    plt.show()
    plt.close(fig)


    return_data = {
        "timestamps": return_timestamps,
        "step_returns": step_returns,
        "cumulative_returns": cum_returns,
        "long_exit_turnover": long_exit_turnover_list,
        "short_exit_turnover": short_exit_turnover_list,
        "long_varieties": long_varieties_each_step,
        "short_varieties": short_varieties_each_step,
        "positions_history": positions_history,   # <--- NEW in return_data
    }


    return return_data


def build_um_funding_events(base_dir: str):
    """
    Returns a dict: {variety: DataFrame[ start_ts, rate, interval_ms ] } sorted by start_ts.
    Uses 8h if the CSV lacks 'funding_interval_hours'.
    """
    out = {}
    variety_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    for variety in tqdm(sorted(variety_dirs), desc="Varieties"):
        vdir = os.path.join(base_dir, variety)
        csv_files = [f for f in os.listdir(vdir) if f.endswith(".csv") and "-fundingRate-" in f]
        frames = []
        for fname in sorted(csv_files):
            fpath = os.path.join(vdir, fname)
            try:
                df = pd.read_csv(fpath)
            except Exception as e:
                print(f"⚠️ Skipping {fpath}: {e}")
                continue

            # Coerce needed columns, fallback to 8h if interval column missing
            if "calc_time" not in df.columns or "last_funding_rate" not in df.columns:
                continue
            df["calc_time"] = pd.to_numeric(df["calc_time"], errors="coerce")
            df["last_funding_rate"] = pd.to_numeric(df["last_funding_rate"], errors="coerce")
            if "funding_interval_hours" in df.columns:
                df["funding_interval_hours"] = pd.to_numeric(df["funding_interval_hours"], errors="coerce").fillna(8)
            else:
                df["funding_interval_hours"] = 8

            df = df.dropna(subset=["calc_time", "last_funding_rate"]).copy()
            df["calc_time"] = df["calc_time"].astype("int64")
            df["last_funding_rate"] = df["last_funding_rate"].astype(float)
            df["interval_ms"] = (df["funding_interval_hours"].astype(float) * 3600_000).astype("int64")

            frames.append(df[["calc_time", "last_funding_rate", "interval_ms"]])

        if not frames:
            continue
        g = pd.concat(frames, ignore_index=True).drop_duplicates().sort_values("calc_time")
        g.rename(columns={"calc_time": "start_ts", "last_funding_rate": "rate"}, inplace=True)
        out[variety] = g.reset_index(drop=True)

    print(f"✅ Built funding events for {len(out)} varieties.")
    return out

from collections import defaultdict
from bisect import bisect_left
import numpy as np
from tqdm import tqdm

def apply_funding_bucketed_to_steps(
    positions_history,
    funding_events,
    close_price_dict=None,
    show_progress=True,
    equal_event_uses_new_positions=False,  # <-- NEW: control equality edge case
):
    """
    Allocate funding PnL to the *backtest step buckets* defined by positions_history.

    We walk the snapshot times in positions_history: t0, t1, t2, ...
    For each interval (t_{k-1}, t_k], we collect all funding events whose start_ts lies
    in that open-closed interval and book their funding PnL into the bucket at t_k.

    Inputs
    ------
    positions_history : dict
        Per-snapshot positions. Supports two shapes:
          A) { ts: { variety: {"shares": int, "type": "long"/"short",
                                "entry_price": float, ["snap_price": float, "notional": float]} } }
          B) { ts: {"positions": { ... as above ... }, "portfolio_value": float } }

        IMPORTANT: Positions held during (t_{k-1} -> t_k] are taken from the snapshot at t_{k-1},
        except when a funding event lands exactly at t_k and you pass
        equal_event_uses_new_positions=True (then we use the t_k snapshot).

    funding_events : dict
        { variety: pandas.DataFrame with columns ["start_ts","rate","interval_ms"] }, sorted by start_ts.
        Each row represents one funding application at start_ts with fraction 'rate'.

    close_price_dict : dict or None
        {(timestamp_ms, variety): price}. Used ONLY when a position lacks
        'notional' and 'snap_price'. We then as-of lookup price at the funding event time.

    show_progress : bool
        If True, shows a tqdm progress bar over varieties.

    equal_event_uses_new_positions : bool
        If True and a funding event has start_ts == t_k, use the post-rebalance
        positions at t_k for notional/side. If False (default), use t_{k-1}.

    Returns
    -------
    dict with:
      - "timestamps": list of snapshot times (same order as positions_history keys)
      - "funding_per_step": list of funding PnL aligned 1:1 with timestamps
                            (first bucket is always 0.0 since there is no prior interval)
      - "cumulative_funding": np.array cumulative sum of funding_per_step
    """

    # --- unify snapshot accessor & order times ---
    snap_times = sorted(positions_history.keys())

    def positions_at(ts):
        snap = positions_history[ts]
        return snap["positions"] if isinstance(snap, dict) and "positions" in snap else snap

    # --- optional: build as-of price index from close_price_dict ---
    if close_price_dict is not None:
        _v2t, _v2p = defaultdict(list), defaultdict(list)
        for (ts, var), px in close_price_dict.items():
            _v2t[var].append(int(ts))
            _v2p[var].append(float(px))
        for var in list(_v2t.keys()):
            arr_ts = np.asarray(_v2t[var], dtype=np.int64)
            arr_px = np.asarray(_v2p[var], dtype=float)
            order = np.argsort(arr_ts)
            _v2t[var] = arr_ts[order]
            _v2p[var] = arr_px[order]

        def price_asof(var, ts):
            ts_arr = _v2t.get(var)
            if ts_arr is None or ts_arr.size == 0:
                return None
            j = np.searchsorted(ts_arr, ts, side="right") - 1
            if j < 0:
                return None
            return float(_v2p[var][j])
    else:
        def price_asof(var, ts):
            return None

    # Precompute which varieties were ever traded (to skip irrelevant symbols fast)
    traded_vars = set()
    for ts in snap_times:
        pm = positions_at(ts)
        if pm:
            traded_vars.update(pm.keys())

    # Initialize funding per step (same length as snap_times)
    funding_per_step = np.zeros(len(snap_times), dtype=float)

    # --- sweep funding events and bucket into steps ---
    iterable = funding_events.items()
    if show_progress:
        iterable = tqdm(iterable, total=len(funding_events), desc="Funding sweep")

    for variety, ev in iterable:
        if variety not in traded_vars or ev is None or len(ev) == 0:
            continue

        # Iterate each funding event for this variety
        for _, row in ev.iterrows():
            start_ts = int(row["start_ts"])
            rate = float(row["rate"])

            k = bisect_left(snap_times, start_ts)  # first snapshot >= start_ts
            if k == 0:
                # event at/before first snapshot -> no prior interval to attribute; skip
                continue
            if k >= len(snap_times):
                # event after the last snapshot -> no step bucket to place it in; skip
                continue

            # Default behavior: positions held over (t_{k-1}, t_k] come from t_{k-1}
            pos_map = positions_at(snap_times[k - 1])

            # Edge case: if the funding event is exactly at t_k, optionally use the new positions at t_k
            if snap_times[k] == start_ts and equal_event_uses_new_positions:
                pos_map = positions_at(snap_times[k])

            if not pos_map:
                continue

            pos = pos_map.get(variety)
            if not pos:
                continue

            shares = int(pos.get("shares", 0))
            if shares == 0:
                continue

            side = 1 if pos.get("type", "long") == "long" else -1

            # Determine notional to use (priority):
            # 1) recorded 'notional' in snapshot
            # 2) recorded 'snap_price' in snapshot
            # 3) as-of price at event time from close_price_dict
            # 4) fallback to 'entry_price'
            if "notional" in pos and pos["notional"] is not None:
                notional = float(abs(pos["notional"]))
            else:
                px = pos.get("snap_price")
                if px is None:
                    px = price_asof(variety, start_ts)
                if px is None:
                    px = pos.get("entry_price")
                if px is None:
                    continue
                notional = abs(shares) * float(px)

            pnl = - side * rate * notional
            funding_per_step[k] += pnl  # book into bucket at t_k

    cumulative_funding = np.cumsum(funding_per_step)

    return {
        "timestamps": snap_times,              # aligned with backtest snapshots
        "funding_per_step": funding_per_step.tolist(),
        "cumulative_funding": cumulative_funding,
    }


def run_variety_pnl_backtest_no_carry_w_fr(
    factor_dict,
    close_price_dict,
    direction="max",
    top_bottom_pct=0.3,
    transaction_fee_pct=0.001,
    factor_name="",
    trade_interval=1,
    inference_interval=30,
    short_exposure=1.0,
    initial_cash=1.0,
    verbose=False,
    save_files=False,
    base_save_dir='...',
    funding_events=None,
    pdf_pages=None   # optional PDF to dump plots
):
    import numpy as np
    import matplotlib.pyplot as plt
    from datetime import datetime
    from textwrap import fill
    from tqdm import tqdm

    timestamps = sorted(factor_dict.keys())[::trade_interval]

    positions = {}
    last_known_prices = {}
    step_returns = []
    return_timestamps = []
    fee_last_step = 0.0
    long_exit_turnover_list = []
    short_exit_turnover_list = []
    long_varieties_each_step = []
    short_varieties_each_step = []
    positions_history = {}

    for i in tqdm(range(1, len(timestamps)), desc="PnL Backtest (No Carry)"):
        t_prev = timestamps[i - 1]
        t_now = timestamps[i]

        # --- PnL from previous positions ---
        total_pnl = 0.0
        for v, pos in positions.items():
            if (t_now, v) not in close_price_dict or (t_prev, v) not in close_price_dict:
                continue
            price_prev = close_price_dict[(t_prev, v)]
            price_now  = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = pos["shares"]

            if pos["type"] == "long":
                pnl = (price_now - price_prev) * shares
            else:
                pnl = (price_prev - price_now) * shares
            total_pnl += pnl

        net_return = (total_pnl - fee_last_step) / initial_cash
        step_returns.append(net_return)
        return_timestamps.append(t_now)

        # --- Build new positions ---
        new_positions = {}
        fee_this_step = 0.0
        snapshot = [(v, val) for v, val in factor_dict[t_now].items() if not np.isnan(val)]
        if not snapshot:
            positions = {}
            fee_last_step = 0.0
            positions_history[t_now] = {}
            continue

        import pandas as pd
        df = pd.DataFrame(snapshot, columns=["variety", "factor"])
        if direction == "min":
            df["factor"] = -df["factor"]

        df = df.sort_values("factor")
        df["rank"] = df["factor"].rank(method="first")
        bottom_threshold = df["rank"].quantile(top_bottom_pct)
        top_threshold    = df["rank"].quantile(1 - top_bottom_pct)

        top_varieties    = set(df[df["rank"] >= top_threshold]["variety"])
        bottom_varieties = set(df[df["rank"] <= bottom_threshold]["variety"])
        all_targets      = top_varieties.union(bottom_varieties)

        capital_per_position = initial_cash / len(all_targets) if all_targets else 0

        for v in all_targets:
            if (t_now, v) not in close_price_dict:
                continue
            price_now = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = int(capital_per_position / (price_now * (1 + transaction_fee_pct)))
            if shares > 0:
                entry_fee = shares * price_now * transaction_fee_pct
                fee_this_step += entry_fee
                pos_type = "long" if v in top_varieties else "short"
                new_positions[v] = {
                    "shares": shares,
                    "entry_price": price_now,
                    "type": pos_type
                }

        # Log positions
        curr_long_positions  = {v: pos for v, pos in new_positions.items() if pos["type"] == "long"}
        curr_short_positions = {v: pos for v, pos in new_positions.items() if pos["type"] == "short"}
        long_varieties_each_step.append(list(curr_long_positions.keys()))
        short_varieties_each_step.append(list(curr_short_positions.keys()))
        long_exit_turnover_list.append(0.0)
        short_exit_turnover_list.append(0.0)

        positions = new_positions
        fee_last_step = fee_this_step
        positions_history[t_now] = new_positions.copy()

    # --- Funding adjustment ---
    
    funding_res = apply_funding_bucketed_to_steps(
        positions_history=positions_history,
        funding_events=funding_events,
        close_price_dict=close_price_dict,
        show_progress=True,
        equal_event_uses_new_positions=True,
    )

    times_bt = return_timestamps
    times_fr = funding_res["timestamps"]
    assert len(times_bt) == len(times_fr) and all(t1 == t2 for t1, t2 in zip(times_bt, times_fr))

    fr_step_returns = np.array(funding_res["funding_per_step"]) / initial_cash
    step_returns_adj = np.array(step_returns) + fr_step_returns

    cum_returns      = np.cumsum(step_returns)
    cum_returns_adj  = np.cumsum(step_returns_adj)
    cum_funding_only = funding_res["cumulative_funding"] / initial_cash

    t_human = [datetime.utcfromtimestamp(ts/1000) for ts in times_bt]

    # --- Title formatting ---
    clean_factor_name = factor_name.strip().replace(" ", "_")
    plot_title = f"{clean_factor_name} | Top/Bottom: {top_bottom_pct}, Fee: {transaction_fee_pct}, Interval: {trade_interval}, Inference Interval: {inference_interval}"

    # --- Page 1: Price vs. Price+Funding ---
    fig1, ax1 = plt.subplots(figsize=(10,5))
    ax1.plot(t_human, cum_returns, label="Cumulative Price PnL")
    ax1.plot(t_human, cum_returns_adj, label="Cumulative Total (Price+FR)")
    ax1.set_title(fill(f"No-Carry PnL Backtest — {plot_title}", width=90), fontsize=10)
    ax1.set_xlabel("Time"); ax1.set_ylabel("Cumulative Return")
    ax1.grid(True); ax1.legend()
    plt.tight_layout()

    if pdf_pages is not None:
        pdf_pages.savefig(fig1)
    plt.close(fig1)

    # --- Page 2: Funding only ---
    fig2, ax2 = plt.subplots(figsize=(10,5))
    ax2.plot(t_human, cum_funding_only, label="Cumulative Funding")
    ax2.set_title(fill(f"Cumulative Funding — {plot_title}", width=90), fontsize=10)
    ax2.set_xlabel("Time"); ax2.set_ylabel("Cumulative Funding Return")
    ax2.grid(True); ax2.legend()
    plt.tight_layout()

    if pdf_pages is not None:
        pdf_pages.savefig(fig2)
    plt.close(fig2)

    return {
        "timestamps": return_timestamps,
        "step_returns": step_returns,
        "cumulative_returns": cum_returns,
        "long_exit_turnover": long_exit_turnover_list,
        "short_exit_turnover": short_exit_turnover_list,
        "long_varieties": long_varieties_each_step,
        "short_varieties": short_varieties_each_step,
        "positions_history": positions_history,
        "cumulative_returns_adj": cum_returns_adj,
        "cumulative_funding": cum_funding_only,
    }






def run_variety_pnl_backtest_carrying_positions_t_t(
    factor_dict,
    close_price_dict,
    direction="max",
    top_bottom_pct=0.3,
    transaction_fee_pct=0.001,
    factor_name="",
    trade_interval=1,
    short_exposure=1.0,
    initial_cash=1.0,
    verbose=False,
    save_files = False,
    base_save_dir = '...'
):
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from datetime import datetime
    from tqdm import tqdm

    timestamps = sorted(factor_dict.keys())[::trade_interval]

    positions = {}  # {variety: {"shares": ..., "entry_price": ..., "type": "long"/"short"}}
    last_known_prices = {}  # {variety: last seen price}
    step_returns = []
    return_timestamps = []
    fee_last_step = 0.0
    long_exit_turnover_list = []
    short_exit_turnover_list = []
    long_varieties_each_step = []
    short_varieties_each_step = []
    for i in tqdm(range(1, len(timestamps)), desc="PnL Backtest with Carrying Positions"):
        t_prev = timestamps[i - 1]
        t_now = timestamps[i]

        # Step 1: Compute PnL from T-1 to T0 on held positions
        total_pnl = 0.0
        for v, pos in positions.items():
            if (t_now, v) not in close_price_dict or (t_prev, v) not in close_price_dict:
                continue
            price_prev = close_price_dict[(t_prev, v)]
            price_now = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = pos["shares"]

            if pos["type"] == "long":
                pnl = (price_now - price_prev) * shares
            else:  # short
                pnl = (price_prev - price_now) * shares

            total_pnl += pnl

        # Step 2: Subtract fees from T-1
        net_return = (total_pnl - fee_last_step) / initial_cash
        step_returns.append(net_return)
        return_timestamps.append(t_now)

        if verbose:
            print(f"[{datetime.utcfromtimestamp(t_now / 1000).strftime('%Y-%m-%d')}] Net Return: {net_return:.4f}")

        # Step 3: Rebalance portfolio
        fee_this_step = 0.0
        new_positions = {}
        snapshot = [(v, val) for v, val in factor_dict[t_now].items() if not np.isnan(val)]
        if not snapshot:
            positions = {}
            fee_last_step = 0
            continue

        df = pd.DataFrame(snapshot, columns=["variety", "factor"])
        if direction == "min":
            df["factor"] = -df["factor"]

        df = df.sort_values("factor")
        df["rank"] = df["factor"].rank(method="first")
        bottom_threshold = df["rank"].quantile(top_bottom_pct)
        top_threshold = df["rank"].quantile(1 - top_bottom_pct)

        top_varieties = set(df[df["rank"] >= top_threshold]["variety"])
        bottom_varieties = set(df[df["rank"] <= bottom_threshold]["variety"])
        all_targets = top_varieties.union(bottom_varieties)

        current_varieties = set(positions.keys())
        exit_varieties = current_varieties - all_targets
        keep_varieties = current_varieties & all_targets
        enter_varieties = all_targets - current_varieties

        if len(enter_varieties) == 0:
            capital_per_position = 0
        else: 
            capital_per_position = initial_cash / len(enter_varieties) if all_targets else 0
        

        # First carry forward positions still in portfolio
        for v in keep_varieties:
            new_positions[v] = positions[v]

        # Exit positions no longer qualifying (record exit fee)
        for v in exit_varieties:
            if (t_now, v) in close_price_dict:
                price_now = close_price_dict[(t_now, v)]
                last_known_prices[v] = price_now
            elif v in last_known_prices:
                price_now = last_known_prices[v]
            else:
                if verbose:
                    print(f"Warning: Cannot exit {v} at {t_now}, no known price.")
                continue

            shares = positions[v]["shares"]
            fee_exit = price_now * shares * transaction_fee_pct
            fee_this_step += fee_exit

        # Enter new positions and record entry fees
        for v in enter_varieties:
            if (t_now, v) not in close_price_dict:
                continue
            price_now = close_price_dict[(t_now, v)]
            last_known_prices[v] = price_now
            shares = int(capital_per_position / (price_now * (1 + transaction_fee_pct)))
            if shares > 0:
                fee_entry = shares * price_now * transaction_fee_pct
                pos_type = "long" if v in top_varieties else "short"
                new_positions[v] = {
                    "shares": shares,
                    "entry_price": price_now,
                    "type": pos_type
                }
                fee_this_step += fee_entry



        prev_long_positions = {v: pos for v, pos in positions.items() if pos["type"] == "long"}
        prev_short_positions = {v: pos for v, pos in positions.items() if pos["type"] == "short"}
        curr_long_positions = {v: pos for v, pos in new_positions.items() if pos["type"] == "long"}
        curr_short_positions = {v: pos for v, pos in new_positions.items() if pos["type"] == "short"}
        long_varieties_each_step.append(list(curr_long_positions.keys()))
        short_varieties_each_step.append(list(curr_short_positions.keys()))

        # Calculate exit turnover for long positions
        long_exit_turnover = 0.0
        for v, pos in prev_long_positions.items():
            if v not in curr_long_positions:
                exit_value = pos["shares"] * last_known_prices.get(v, 0)
                long_exit_turnover += exit_value

        # Calculate exit turnover for short positions
        short_exit_turnover = 0.0
        for v, pos in prev_short_positions.items():
            if v not in curr_short_positions:
                exit_value = pos["shares"] * last_known_prices.get(v, 0)
                short_exit_turnover += exit_value

        # Calculate total portfolio value (based on previous positions)
        prev_long_value = sum(
            pos["shares"] * last_known_prices.get(v, 0)
            for v, pos in prev_long_positions.items()
        )
        prev_short_value = sum(
            pos["shares"] * last_known_prices.get(v, 0)
            for v, pos in prev_short_positions.items()
        )

        # Normalize turnover to get percentages
        long_exit_turnover_pct = (long_exit_turnover / prev_long_value * 100) if prev_long_value > 0 else 0
        short_exit_turnover_pct = (short_exit_turnover / prev_short_value * 100) if prev_short_value > 0 else 0

        long_exit_turnover_list.append(long_exit_turnover_pct)
        short_exit_turnover_list.append(short_exit_turnover_pct)

        #########################
        positions = new_positions
        fee_last_step = fee_this_step

    # Plot cumulative returns (non-compounded)
    cum_returns = np.cumsum(step_returns)
    plt.figure(figsize=(10, 5))
    eps = 1e-8  # or similar, depending on numerical precision needs

    sharpe_ratio_annualized = (
        np.array(step_returns).mean() / (np.array(step_returns).std() + eps)
    ) * np.sqrt(365 * (1440 / trade_interval))


    running_max = np.maximum.accumulate(cum_returns)
    drawdowns = (running_max - cum_returns)   # Add eps to avoid divide-by-zero
    max_drawdown = drawdowns.max()




    plt.plot([datetime.utcfromtimestamp(ts / 1000) for ts in return_timestamps], cum_returns)
    sharpe_str = f"Sharpe (annualized): {sharpe_ratio_annualized:.2f}"
    # drawdown_str = f"Max Drawdown: {max_drawdown}"

    # Add to legend
    # plt.legend([f"Cumulative Return\n{sharpe_str}\n{drawdown_str}"])
    # plt.legend(title=f"{sharpe_str}\n{drawdown_str}", loc="best")
    plt.legend(title=f"{sharpe_str}", loc="best")

    
    clean_factor_name = factor_name.strip().replace(" ", "_")
    plot_title = f"{clean_factor_name} | Top/Bottom: {top_bottom_pct}, Fee: {transaction_fee_pct}, Trade Interval: {trade_interval}"
    plt.title(f"Carrying Position PnL Backtest — {plot_title}")
    plt.xlabel("Time")
    plt.ylabel("Cumulative Return (sum of per-step returns)")
    plt.grid(True)
    plt.tight_layout()

    # Save plot
    if save_files: 
        save_subdir = os.path.join(base_save_dir, clean_factor_name)
        os.makedirs(save_subdir, exist_ok=True)
        filename_core = f"{top_bottom_pct}_{transaction_fee_pct}_{clean_factor_name}_{trade_interval}"
        plt.savefig(os.path.join(save_subdir, filename_core + ".png"))





    plt.show()
    
    return_data = {
        "timestamps": return_timestamps,
        "step_returns": step_returns,
        "cumulative_returns": cum_returns,
        "long_exit_turnover": long_exit_turnover_list,
        "short_exit_turnover": short_exit_turnover_list,
        "long_varieties": long_varieties_each_step,
        "short_varieties": short_varieties_each_step,
    }

    if save_files: 
        return_df_dir = os.path.join(save_subdir, "return_df")
        os.makedirs(return_df_dir, exist_ok=True)

        with open(os.path.join(return_df_dir, filename_core + ".pkl"), "wb") as f:
            pickle.dump(return_data, f)
    
    

    return return_data



