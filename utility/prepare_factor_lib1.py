import os
import gc
import torch 
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime, timezone
import pickle
import sys
sys.path.append("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um")
from factor_design import *
from factor_proc import *


factor_list = [
    "momentum",
    "volatility",
    "OFI",
    "liquidity",
    "range_expansion",
    "vwap_deviation",
    "trade_intensity",
    "market_pressure",
    "rolling_skewness",
    "bid_ask_imbalance",
    "TSI",
    "RSI",
    "ATR",
    "ROC",
    "mean_reversion",
    "rolling_kurtosis",
    "z_score",
    "weighted_vwap_dev",
    "PVT",
    "BBW"
]


# Append alpha_01 ... alpha_40
factor_list += [f"alpha_{i:02d}" for i in range(1, 41)]


for year in [2020, 2021, 2022, 2023, 2024]:
    print(f'Processing year {year}...')
    parallel_design_all_months(
        year=year,
        window_size=70,
        data_repo="/finance_ML/user_home/zhanghaohan/bit/saved_data_um",
        save_path="/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/factor_cache",
        dict_name="initial_plus_intern_factors_lib1_window70",
        surviving_varieties_path="/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/aux_var/um_surviving_varieties.pkl",
        months_to_run=[1,2,3,4,5,6,7,8,9,10,11,12],
        num_processes=12,  # Or None for auto
        factor_list=factor_list
    )