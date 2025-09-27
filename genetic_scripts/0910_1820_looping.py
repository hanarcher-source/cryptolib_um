import sys
sys.path.append("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um")

import os
import pickle
from datetime import datetime
from glob import glob

from factor_design import *
from factor_proc import *
from genetic_programming import *

# =========================
# Global config
# =========================
FULL_START_YEAR  = 2020
FULL_START_MONTH = 1
FULL_END_YEAR    = 2024
FULL_END_MONTH   = 12

intervals = [30, 60, 90, 120, 180, 210, 240]

base_root = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store"
factor_store_path = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/factor_cache"
dict_name = "initial_plus_intern_factors_lib1_window70"
data_repo = "/finance_ML/user_home/zhanghaohan/bit/saved_data_um"

factor_list = [
    "momentum","volatility","OFI","liquidity","range_expansion","vwap_deviation",
    "trade_intensity","market_pressure","rolling_skewness","bid_ask_imbalance","TSI","RSI",
    "ATR","ROC","mean_reversion","rolling_kurtosis","z_score","weighted_vwap_dev","PVT","BBW",
]



# factor_list += [f"alpha_{i:02d}" for i in range(1, 41)]

with open("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/aux_var/um_surviving_varieties.pkl", "rb") as f:
    surviving_varieties = sorted(list(pickle.load(f)))


# =========================
# Half-year span generator (inclusive)
# Yields (y_start, m_start, y_end, m_end) for H1 and H2 chunks
# Clips to [FULL_START, FULL_END]
# =========================
def half_year_spans_inclusive(sy, sm, ey, em):
    start = (sy, sm)
    end   = (ey, em)
    for y in range(sy, ey + 1):
        # H1: Jan–Jun
        h1_start, h1_end = (y, 1), (y, 6)
        if not (h1_end < start or h1_start > end):
            ys, ms = max(h1_start, start)
            ye, me = min(h1_end, end)
            yield ys, ms, ye, me
        # H2: Jul–Dec
        h2_start, h2_end = (y, 7), (y, 12)
        if not (h2_end < start or h2_start > end):
            ys, ms = max(h2_start, start)
            ye, me = min(h2_end, end)
            yield ys, ms, ye, me


# =========================
# Tee logger to mirror stdout/stderr to file and console
# =========================
class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


# =========================
# Main loop over half-years
# =========================
for (train_start_year, train_start_month, train_end_year, train_end_month) in half_year_spans_inclusive(
    FULL_START_YEAR, FULL_START_MONTH, FULL_END_YEAR, FULL_END_MONTH
):
    # Unique experiment name per span (include microseconds + span label)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    experiment_name = (
        f"train_{train_start_year:04d}{train_start_month:02d}_"
        f"{train_end_year:04d}{train_end_month:02d}_{ts_str}"
    )

    # --- directories ---
    run_dir = os.path.join(base_root, experiment_name)
    symbolic_obj_dir     = os.path.join(run_dir, "symbolic_obj_dir")
    inference_save_path  = os.path.join(run_dir, "inference_save_path")
    expression_save_path = os.path.join(run_dir, "expression_save_path")
    os.makedirs(symbolic_obj_dir, exist_ok=True)
    os.makedirs(inference_save_path, exist_ok=True)
    os.makedirs(expression_save_path, exist_ok=True)

    # --- setup tee logging to file + console for this experiment ---
    log_stdout_path = os.path.join(run_dir, "terminal_output.log")
    log_file = open(log_stdout_path, "w", buffering=1)  # line-buffered

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    try:
        print(f"\n🚀 Running experiment: {experiment_name}")
        print("All terminal output is being logged to:", log_stdout_path)

        # --- prices for this span ---
        print("📦 Building close_price_dict ...")
        close_price_dict = price_dict_construction_span(
            unique_varieties=surviving_varieties,
            data_repo=data_repo,
            start_year=train_start_year, start_month=train_start_month,
            end_year=train_end_year,   end_month=train_end_month,
        )
        print(f"✅ close_price_dict entries: {len(close_price_dict):,}")

        # --- factors for this span (normalized per-timestamp across varieties) ---
        print("📦 Loading & normalizing factor dict ...")
        combined_factor_dict = combine_n_normalize_factors_span(
            factor_store_path=factor_store_path,
            start_year=train_start_year,
            start_month=train_start_month,
            end_year=train_end_year,
            end_month=train_end_month,
            dict_name=dict_name,
            strict=False,
            factor_list=factor_list,
        )

        num_factor_entries = len(combined_factor_dict)
        unique_ts = len({ts for (ts, _) in combined_factor_dict.keys()})
        unique_vars_in_factors = len({v for (_, v) in combined_factor_dict.keys()})
        print(f"✅ combined_factor_dict entries: {num_factor_entries:,} | unique ts: {unique_ts:,} | unique varieties: {unique_vars_in_factors:,}")

        # --- train one symbolic object per interval ---
        print("🧬 Training symbolic models ...")
        genetic_factor_combine(
            intervals=intervals,
            save_expr_dir=expression_save_path,
            symbolic_obj_dir=symbolic_obj_dir,
            combined_factors_dict=combined_factor_dict,
            symbolic_variable_name=experiment_name,
            close_price_dict=close_price_dict,
        )
        print("✅ Training done.")

        # --- inference per interval ---
        print("🔎 Inference per interval ...")
        results_by_interval = {}
        for interval in intervals:
            symbolic_path = os.path.join(symbolic_obj_dir, f"{experiment_name}_{interval}.pkl")
            if not os.path.exists(symbolic_path):
                candidates = glob(os.path.join(symbolic_obj_dir, f"*_{interval}.pkl"))
                if not candidates:
                    print(f"⚠️ No symbolic object for interval {interval} in {symbolic_obj_dir}")
                    continue
                symbolic_path = max(candidates, key=os.path.getmtime)

        #     inferred = genetic_inference(
        #         symbolic_path=symbolic_path,
        #         inference_save_path=inference_save_path,
        #         symbolic_variable_name=experiment_name,
        #         combined_factors_dict=combined_factor_dict,
        #         close_price_dict=close_price_dict,
        #         interval=interval,
        #     )
        #     results_by_interval[interval] = inferred

        # print("✅ Inferred intervals:", sorted(results_by_interval))

        # --- log this span ---
        log_path = os.path.join(run_dir, "experiment_log.txt")
        with open(log_path, "w", encoding="utf-8") as logf:
            logf.write("=== Experiment Metadata ===\n")
            logf.write(f"experiment_name        : {experiment_name}\n")
            logf.write(f"created_at_local       : {datetime.now().isoformat(timespec='seconds')}\n")

            logf.write("\n--- Training Span ---\n")
            logf.write(f"train_start            : {train_start_year:04d}-{train_start_month:02d}\n")
            logf.write(f"train_end              : {train_end_year:04d}-{train_end_month:02d}\n")

            logf.write("\n--- Data Paths ---\n")
            logf.write(f"factor_store_path      : {factor_store_path}\n")
            logf.write(f"dict_name              : {dict_name}\n")
            logf.write(f"data_repo (UM prices)  : {data_repo}\n")
            logf.write(f"surviving_varieties_n  : {len(surviving_varieties)}\n")

            logf.write("\n--- Normalization ---\n")
            logf.write("type                   : per-timestamp min-max across varieties\n")
            logf.write(f"selected_factors_n     : {len(factor_list)}\n")
            logf.write("selected_factors       : " + ", ".join(factor_list) + "\n")

            logf.write("\n--- Loaded Factor Dict ---\n")
            logf.write(f"entries                : {num_factor_entries}\n")
            logf.write(f"unique_timestamps      : {unique_ts}\n")
            logf.write(f"unique_varieties       : {unique_vars_in_factors}\n")

            logf.write("\n--- Intervals & Outputs ---\n")
            logf.write(f"intervals              : {intervals}\n")
            logf.write(f"run_dir                : {run_dir}\n")
            logf.write(f"symbolic_obj_dir       : {symbolic_obj_dir}\n")
            logf.write(f"inference_save_path    : {inference_save_path}\n")
            logf.write(f"expression_save_path   : {expression_save_path}\n")

        print(f"🧾 Wrote experiment log to: {log_path}")

    finally:
        # restore std streams and close log file
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        try:
            log_file.close()
        except Exception:
            pass
