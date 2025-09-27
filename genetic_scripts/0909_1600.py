import sys
sys.path.append("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um")

import os
import pickle
from datetime import datetime
from glob import glob

from factor_design import *
from factor_proc import *
from genetic_programming import *
# -------------------------
# 1) Config
# -------------------------
train_start_year  = 2020
train_start_month = 1
train_end_year    = 2020
train_end_month   = 6

intervals = [30,60,90]  # one symbolic object per interval

# Sanity check
if (train_end_year, train_end_month) < (train_start_year, train_start_month):
    raise ValueError("End (year, month) must be >= start (year, month).")

# Timestamp suffix for uniqueness
ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
experiment_name = f"train_{train_start_year:04d}{train_start_month:02d}_{train_end_year:04d}{train_end_month:02d}_{ts_str}"
print("Experiment:", experiment_name)

# Paths
base_root = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store"
run_dir = os.path.join(base_root, experiment_name)

symbolic_obj_dir     = os.path.join(run_dir, "symbolic_obj_dir")
inference_save_path  = os.path.join(run_dir, "inference_save_path")
expression_save_path = os.path.join(run_dir, "expression_save_path")

os.makedirs(symbolic_obj_dir, exist_ok=True)
os.makedirs(inference_save_path, exist_ok=True)
os.makedirs(expression_save_path, exist_ok=True)

print("📂 Created/using directories:")
print("run_dir             :", run_dir)
print("symbolic_obj_dir    :", symbolic_obj_dir)
print("inference_save_path :", inference_save_path)
print("expression_save_path:", expression_save_path)

# Factor cache config
factor_store_path = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/factor_cache"
dict_name = "initial_plus_intern_factors_lib1_window70"

# Factors to include
factor_list = [
    "momentum","volatility","OFI","liquidity","range_expansion","vwap_deviation",
    "trade_intensity","market_pressure","rolling_skewness","bid_ask_imbalance","TSI","RSI",
    "ATR","ROC","mean_reversion","rolling_kurtosis","z_score","weighted_vwap_dev","PVT","BBW",
]

# -------------------------
# 2) Universe & prices
# -------------------------
with open("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/aux_var/um_surviving_varieties.pkl", "rb") as f:
    surviving_varieties = sorted(list(pickle.load(f)))

data_repo = "/finance_ML/user_home/zhanghaohan/bit/saved_data_um"
close_price_dict = price_dict_construction_span(
    unique_varieties=surviving_varieties,
    data_repo=data_repo,
    start_year=train_start_year, start_month=train_start_month,
    end_year=train_end_year,   end_month=train_end_month,
)

# -------------------------
# 3) Load & normalize factors (only selected)
# -------------------------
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

# Basic counts for logging
num_factor_entries = len(combined_factor_dict)
unique_ts = len({ts for (ts, _) in combined_factor_dict.keys()})
unique_vars_in_factors = len({v for (_, v) in combined_factor_dict.keys()})


# -------------------------
# 4) Train symbolic models (one per interval)
# -------------------------
genetic_factor_combine(
    intervals=intervals,
    save_expr_dir=expression_save_path,
    symbolic_obj_dir=symbolic_obj_dir,
    combined_factors_dict=combined_factor_dict,
    symbolic_variable_name=experiment_name,
    close_price_dict=close_price_dict,
)

# -------------------------
# 5) Inference (per interval)
# -------------------------
symbolic_variable_name = experiment_name
results_by_interval = {}

for interval in intervals:
    # expected path per your convention
    symbolic_path = os.path.join(symbolic_obj_dir, f"{symbolic_variable_name}_{interval}.pkl")

    # optional fallback to any "*_{interval}.pkl" if exact name isn't found
    if not os.path.exists(symbolic_path):
        candidates = glob(os.path.join(symbolic_obj_dir, f"*_{interval}.pkl"))
        if not candidates:
            print(f"⚠️ No symbolic object for interval {interval} in {symbolic_obj_dir}")
            continue
        symbolic_path = max(candidates, key=os.path.getmtime)

    inferred = genetic_inference(
        symbolic_path=symbolic_path,
        inference_save_path=inference_save_path,
        symbolic_variable_name=symbolic_variable_name,
        combined_factors_dict=combined_factor_dict,
        close_price_dict=close_price_dict,
        interval=interval,
    )
    results_by_interval[interval] = inferred

print("✅ Inferred intervals:", sorted(results_by_interval))

# -------------------------
# 6) Log experiment metadata
# -------------------------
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
