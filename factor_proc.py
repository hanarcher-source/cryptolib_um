import pickle
import os
from collections import defaultdict
import numpy as np
from tqdm import tqdm
from torch.utils.data import ConcatDataset
import pandas as pd


def combine_n_normalize_factors(factor_store_path, year,month_start,month_end,dict_name):
        
    # Directory where factor dicts are stored
    base_path = factor_store_path
    combined_factors_dict = {}

    # Loop through January to June
    for month in range(month_start, month_end):
        print(month)
        file_path = os.path.join(base_path, f"{year}_{month:02d}_{dict_name}.pkl")
        with open(file_path, "rb") as f:
            month_dict = pickle.load(f)
            combined_factors_dict.update(month_dict)

    print(f"✅ Combined factor dict entries: {len(combined_factors_dict)}")
        # Get the first (any) key in the dict
    first_key = next(iter(combined_factors_dict))
    # Use that key to get the factor names
    factor_names = list(combined_factors_dict[first_key].keys())


    
    def extract_varieties_by_time(factors_dict):
        """Create a dictionary where each key is a timestamp and the value is the list of varieties at that time."""
        result = {}
        for (timestamp, variety) in tqdm(factors_dict.keys(), desc="Extracting varieties by timestamp"):
            if timestamp not in result:
                result[timestamp] = []
            result[timestamp].append(variety)
        return result

    # ✅ Usage
    varieties_by_time = extract_varieties_by_time(combined_factors_dict)

    unique_varieties = sorted({variety for (_, variety) in combined_factors_dict.keys()})

    print("⚙️ Applying per-timestamp min-max normalization...")

    # First, organize factor vectors per timestamp
    per_t_factors = defaultdict(list)
    for (timestamp, variety), factor_dict in tqdm(combined_factors_dict.items(), desc="Grouping by timestamp"):
        per_t_factors[timestamp].append(((timestamp, variety), np.array(list(factor_dict.values()))))

    # Apply min-max scaling for each timestamp across all varieties
    normalized_combined_factors_dict = {}

    for t, items in tqdm(per_t_factors.items(), desc="Normalizing per timestamp"):
        keys, vecs = zip(*items)
        mat = np.array(vecs)  # shape: (n_varieties, n_factors)

        # Min-max normalization (feature-wise)
        min_vals = np.nanmin(mat, axis=0)
        max_vals = np.nanmax(mat, axis=0)
        denom = np.where(max_vals - min_vals == 0, 1, max_vals - min_vals)
        norm_mat = (mat - min_vals) / denom

        for key, norm_vec in zip(keys, norm_mat):
            norm_dict = dict(zip(factor_names, norm_vec))
            normalized_combined_factors_dict[key] = norm_dict

    # ✅ Replace the original dict with the normalized one
    combined_factors_dict = normalized_combined_factors_dict
    
    
    return combined_factors_dict
    
    
    
def _month_iter(start_year: int, start_month: int, end_year: int, end_month: int):
    if (end_year, end_month) < (start_year, start_month):
        raise ValueError("End (year, month) must be >= start (year, month).")
    y, m = start_year, start_month
    while (y, m) <= (end_year, end_month):
        yield y, m
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
def combine_n_normalize_factors_span(
    factor_store_path: str,
    start_year: int,
    start_month: int,
    end_year: int,
    end_month: int,
    dict_name: str,
    strict: bool = False,
    factor_list=None, 
):
    """
    Load monthly factor dict pickles named '{YYYY}_{MM}_{dict_name}.pkl'
    across an inclusive (year, month) span, merge, and apply per-timestamp
    min-max normalization (feature-wise) across varieties.

    If `factor_list` is provided, only those factors are extracted & normalized.

    Returns a dict with the SAME keys (timestamp, variety) as loaded,
    but values are normalized dicts containing only the requested factors.
    """
    base_path = factor_store_path
    combined_factors_dict = {}

    # 1) Load & combine across the span
    loaded_count = 0
    total_months = (end_year - start_year) * 12 + (end_month - start_month) + 1

    for y, m in tqdm(
        _month_iter(start_year, start_month, end_year, end_month),
        total=total_months,
        desc=f"Loading factor months for '{dict_name}'",
    ):
        fname = f"{y}_{m:02d}_{dict_name}.pkl"
        fpath = os.path.join(base_path, fname)
        if not os.path.exists(fpath):
            msg = f"⚠️ Missing file: {fpath}"
            if strict:
                raise FileNotFoundError(msg)
            else:
                print(msg)
                continue
        try:
            with open(fpath, "rb") as f:
                month_dict = pickle.load(f)
            combined_factors_dict.update(month_dict)  # later overwrites earlier on collision
            loaded_count += 1
        except Exception as e:
            msg = f"⚠️ Failed to load {fpath}: {e}"
            if strict:
                raise
            else:
                print(msg)

    if not combined_factors_dict:
        raise ValueError("No factor data loaded for the requested span.")

    print(f"✅ Loaded {loaded_count} month files. Combined entries: {len(combined_factors_dict):,}")

    # 2) Decide factor order to extract
    if factor_list is None:
        first_key = next(iter(combined_factors_dict))
        factor_names = list(combined_factors_dict[first_key].keys())
        print(f"ℹ️ Using all {len(factor_names)} factors found in first entry.")
    else:
        factor_names = list(factor_list)
        print(f"ℹ️ Restricting to {len(factor_names)} requested factors.")

    # 3) Group by timestamp, extract only selected factors
    per_t_factors = defaultdict(list)
    for (timestamp, variety), factor_dict in tqdm(combined_factors_dict.items(), desc="Grouping by timestamp"):
        vec = np.array([factor_dict.get(name, np.nan) for name in factor_names], dtype=float)
        per_t_factors[timestamp].append(((timestamp, variety), vec))

    # 4) Per-timestamp min-max normalization across varieties (feature-wise)
    normalized_combined_factors_dict = {}
    for t, items in tqdm(per_t_factors.items(), desc="Normalizing per timestamp"):
        if not items:
            continue
        keys, vecs = zip(*items)
        mat = np.vstack(vecs)  # shape: (n_varieties, n_selected_factors)

        with np.errstate(all='ignore'):
            min_vals = np.nanmin(mat, axis=0)
            max_vals = np.nanmax(mat, axis=0)

        denom = np.where((max_vals - min_vals) == 0, 1.0, (max_vals - min_vals))
        norm_mat = (mat - min_vals) / denom

        for key, norm_vec in zip(keys, norm_mat):
            normalized_combined_factors_dict[key] = dict(zip(factor_names, norm_vec))

    print(f"✅ Normalized entries: {len(normalized_combined_factors_dict):,}")
    return normalized_combined_factors_dict







def price_dict_construction(unique_varieties,data_repo,year,month_start,month_end):

    # ✅ Base Paths

    # ✅ Initialize dictionary to hold data
    rolling_windows_cache = {}

    # ✅ Loop through January to June
    for month in range(month_start, month_end):
        month_str = f"{year}-{month:02d}"
        print(f"\n📅 Loading data for: {month_str}")

        for variety in tqdm(unique_varieties, desc=f"Processing Varieties for {month_str}"):
            file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")

            if os.path.exists(file_path):
                df = pd.read_csv(file_path, header=None)
                df.columns = [
                    "open_time", "open", "high", "low", "close", "volume", "close_time",
                    "base_asset_vol", "num_trades", "taker_buy_vol", "taker_buy_base_asset_vol", "ignore"
                ]
                df["open_time"] = df["open_time"].astype(int)
                df["variety"] = variety
                if variety in rolling_windows_cache:
                    rolling_windows_cache[variety].append(df)
                else:
                    rolling_windows_cache[variety] = [df]
            # else:
            #     print(f"⚠️ Missing file: {file_path}")

    # ✅ Concatenate all data into a single DataFrame

    all_dfs = []
    for df_list in rolling_windows_cache.values():
        all_dfs.extend(df_list)  # flatten list of lists
    combined_df = pd.concat(all_dfs, ignore_index=True)
    print(f"✅ Successfully loaded data from {len(rolling_windows_cache)} varieties.")
    # else:
    #     combined_df = pd.DataFrame()
    #     print("⚠️ No valid data files found.")

    print(f"📊 Final concatenated dataset shape: {combined_df.shape}")


    # ✅ Convert combined_df into a dictionary with (open_time, variety) as keys and close price as values
    close_price_dict = {}

    print("🔄 Creating close price dictionary...")
    for _, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc="Processing Rows", unit="row"):
        close_price_dict[(row["open_time"], row["variety"])] = row["close"]

    print(f"✅ Created dictionary with {len(close_price_dict)} entries.")
    return close_price_dict



import os
import pandas as pd
from tqdm import tqdm

def price_dict_construction_span(unique_varieties,
                                 data_repo,
                                 start_year, start_month,
                                 end_year, end_month):
    """
    Build {(open_time:int, variety:str) -> close:float} across a month span (inclusive).
    Assumptions for headered CSVs:
      open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore
    """

    assert 1 <= start_month <= 12 and 1 <= end_month <= 12, "Months must be in 1..12"
    if (end_year, end_month) < (start_year, start_month):
        raise ValueError("End (year, month) must be >= start (year, month)")

    def month_iter(sy, sm, ey, em):
        y, m = sy, sm
        while (y, m) <= (ey, em):
            yield y, m
            if m == 12:
                y, m = y + 1, 1
            else:
                m += 1

    def has_header(file_path: str) -> bool:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.lstrip("\ufeff").strip()
                if s:
                    return s.lower().startswith("open_time,")
        return False  # empty file → treat as no header

    close_price_dict = {}
    total_found_files = 0
    total_missing_files = 0
    total_dropped_rows = 0

    for year, month in month_iter(start_year, start_month, end_year, end_month):
        month_str = f"{year}-{month:02d}"
        print(f"\n📅 Loading data for: {month_str}")

        for variety in tqdm(list(unique_varieties), desc=f"Processing Varieties for {month_str}"):
            file_path = os.path.join(data_repo, variety, f"{variety}-1m-{month_str}.csv")
            if not os.path.exists(file_path):
                total_missing_files += 1
                continue

            hdr = has_header(file_path)

            try:
                df = pd.read_csv(
                    file_path,
                    header=0 if hdr else None,
                    usecols=[0, 4],           # 0=open_time, 4=close
                    low_memory=False
                )
            except Exception as e:
                print(f"❌ Read error, skipping {file_path}: {e}")
                continue

            df.columns = ["open_time", "close"]  # rename regardless of header

            # Coerce & drop bad rows
            ot = pd.to_numeric(df["open_time"], errors="coerce")
            cl = pd.to_numeric(df["close"], errors="coerce")
            good = ot.notna() & cl.notna()
            dropped = int((~good).sum())
            if dropped:
                total_dropped_rows += dropped

            df = df.loc[good].copy()
            df["open_time"] = ot.loc[good].astype("int64")
            df["close"] = cl.loc[good].astype(float)

            for ot_val, cl_val in zip(df["open_time"].values, df["close"].values):
                close_price_dict[(ot_val, variety)] = cl_val

            total_found_files += 1

    print(f"\n✅ Finished. Files loaded: {total_found_files}, files missing: {total_missing_files}.")
    if total_dropped_rows:
        print(f"🧼 Total dropped rows due to bad values: {total_dropped_rows}")
    print(f"✅ Created dictionary with {len(close_price_dict)} entries.")
    return close_price_dict
