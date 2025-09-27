#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import sys
sys.path.append("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um")
import os
import pickle
from datetime import datetime
from glob import glob
from factor_design import *
from factor_proc import *
from genetic_programming import *
from backtest import *
import pickle

# exp_dir = '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202001_202006_20250912_110827_774080'
funding_events = build_um_funding_events('/finance_ML/user_home/zhanghaohan/bit/saved_data_um_funding_rate')
for exp_dir in [
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202001_202006_20250912_110827_774080',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202007_202012_20250912_125548_489684',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202101_202106_20250912_182400_080475',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202107_202112_20250913_040815_502405',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202201_202206_20250913_143641_552253',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202207_202212_20250914_005230_540610',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202301_202306_20250914_110925_131842',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202307_202312_20250914_212359_082827',
    '/finance_ML/user_home/zhanghaohan/bit/cryptolib_um_data/backtest_prep_store/train_202401_202406_20250915_083021_878352'
    ]:   
    data_repo = "/finance_ML/user_home/zhanghaohan/bit/saved_data_um"


    # In[2]:


    symbolic_obj_dir = os.path.join(exp_dir, "symbolic_obj_dir")


    # In[3]:


    import os
    import re


    backtest_months = 6  # e.g., months right after train_end
    def derive_backtest_span(exp_dir: str, backtest_months: int):
        """
        Read train_start/train_end from experiment_log.txt in `exp_dir` and
        compute a backtest span of `backtest_months` months immediately after train_end (inclusive).

        Returns:
            (backtest_start_year, backtest_start_month, backtest_end_year, backtest_end_month)
        """
        import os, re

        if backtest_months <= 0:
            raise ValueError("backtest_months must be a positive integer")

        def _read_train_span_from_log(log_path: str):
            if not os.path.exists(log_path):
                raise FileNotFoundError(f"experiment_log.txt not found under {os.path.dirname(log_path)}")

            start_ym, end_ym = None, None
            ym_pat = re.compile(r'(\d{4})-(\d{2})')

            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s.startswith("train_start"):
                        m = ym_pat.search(s)
                        if m:
                            start_ym = (int(m.group(1)), int(m.group(2)))
                    elif s.startswith("train_end"):
                        m = ym_pat.search(s)
                        if m:
                            end_ym = (int(m.group(1)), int(m.group(2)))

            if start_ym is None or end_ym is None:
                raise ValueError("Could not find train_start/train_end in experiment_log.txt")

            return start_ym, end_ym

        def _add_months(year: int, month: int, delta: int):
            """Return (year, month) after adding `delta` months to (year, month)."""
            idx = year * 12 + (month - 1) + delta
            y, m0 = divmod(idx, 12)
            return y, m0 + 1

        log_path = os.path.join(exp_dir, "experiment_log.txt")
        (_, _), (te_y, te_m) = _read_train_span_from_log(log_path)

        # Start month is the month immediately after train_end
        bt_start_y, bt_start_m = _add_months(te_y, te_m, 1)
        # Inclusive end spans `backtest_months` months from that start
        bt_end_y, bt_end_m = _add_months(bt_start_y, bt_start_m, backtest_months - 1)

        return bt_start_y, bt_start_m, bt_end_y, bt_end_m


    # ---- use it ----
    (backtest_start_year,
    backtest_start_month,
    backtest_end_year,
    backtest_end_month) = derive_backtest_span(exp_dir, backtest_months)

    print("Backtest start:", backtest_start_year, backtest_start_month)
    print("Backtest end  :", backtest_end_year, backtest_end_month)



    # In[4]:


    import os
    import re

    def extract_paths_and_factors(exp_dir: str):
        """
        Read <exp_dir>/experiment_log.txt and return:
        - factor_store_path (str)
        - dict_name (str)
        - selected_factors (list[str])
        """
        log_path = os.path.join(exp_dir, "experiment_log.txt")
        if not os.path.exists(log_path):
            raise FileNotFoundError(f"experiment_log.txt not found under {exp_dir}")

        with open(log_path, "r", encoding="utf-8") as f:
            text = f.read()

        def grab(key: str):
            # Match a line starting with the key, then ':', then value
            m = re.search(rf'^{re.escape(key)}\s*:\s*(.+)$', text, flags=re.MULTILINE)
            return m.group(1).strip() if m else None

        factor_store_path = grab("factor_store_path")
        dict_name         = grab("dict_name")
        factors_line      = grab("selected_factors")

        selected_factors = []
        if factors_line:
            # Split by comma, trim whitespace, drop empties
            selected_factors = [s.strip() for s in factors_line.split(",") if s.strip()]

        if factor_store_path is None or dict_name is None:
            raise ValueError("Could not find required fields in experiment_log.txt")

        return factor_store_path, dict_name, selected_factors

    # ---- usage ----
    factor_store_path, dict_name, selected_factors = extract_paths_and_factors(exp_dir)

    print("factor_store_path:", factor_store_path)
    print("dict_name:", dict_name)
    print("selected_factors (n={}):".format(len(selected_factors)), selected_factors[:5], "...")


    # In[5]:


    with open("/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/aux_var/um_surviving_varieties.pkl", "rb") as f:
        surviving_varieties = sorted(list(pickle.load(f)))


    # In[6]:


    close_price_dict = price_dict_construction_span(
        unique_varieties=surviving_varieties,
        data_repo=data_repo,
        start_year=backtest_start_year, start_month=backtest_start_month,
        end_year=backtest_end_year,   end_month=backtest_end_month,
    )


    # In[7]:


    combined_factor_dict = combine_n_normalize_factors_span(
        factor_store_path=factor_store_path,
        start_year=backtest_start_year,
        start_month=backtest_start_month,
        end_year=backtest_end_year,
        end_month=backtest_end_month,
        dict_name=dict_name,
        strict=False,
        factor_list=selected_factors,
    )


    # In[8]:


    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    # pdf_path = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/backtest_scripts/all_plots.pdf"
    # pdf = PdfPages(pdf_path)

    # # Example plots
    # plt.plot([1,2,3], [4,5,6])
    # pdf.savefig()  # saves current figure
    # plt.close()

    # plt.hist([1,1,2,3,5,8])
    # pdf.savefig()
    # plt.close()

    # pdf.close()
    # print(f"✅ All plots saved into {pdf_path}")


    # In[9]:


    def make_pdf_path(exp_dir: str, backtest_months: int,
                    base_pdf_dir: str = "/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/backtest_scripts/saved_pdf_results") -> str:
        os.makedirs(base_pdf_dir, exist_ok=True)
        exp_name = os.path.basename(os.path.normpath(exp_dir))
        # ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        pdf_filename = f"{exp_name}_bt{backtest_months}m_FR.pdf"
        return os.path.join(base_pdf_dir, pdf_filename)

    # --- usage ---


    pdf_path = make_pdf_path(exp_dir, backtest_months)

    print("pdf_path:", pdf_path)


    # In[10]:


    from collections import defaultdict
    import os


    inference_dir_path = os.path.join(exp_dir, "inference_save_path")
    os.makedirs(inference_dir_path, exist_ok=True)

    # Optional: a mapping from file_path -> (interval, program_index)
    file_meta = {}
    with PdfPages(pdf_path) as pdf:
        # for filename in os.listdir(inference_dir_path):
        #     if not filename.endswith(".pkl"):
        #         continue

        #     file_path = os.path.join(inference_dir_path, filename)

        #     # strip ".pkl" then split from the right: <exp_name>_<interval>_<program_index>
        #     stem = os.path.splitext(filename)[0]
        #     try:
        #         _, interval_str, program_index_str = stem.rsplit("_", 2)
        #         inference_interval = int(interval_str)        # <-- the "30" you want

        #         program_index = int(program_index_str)        # e.g., the trailing "0"
        #     except ValueError:
        #         # Filename not matching the expected pattern; skip it
        #         print(f"Skipping (unexpected name): {filename}")
        #         continue

        #     if not os.path.isfile(file_path):
        #         continue

        for filename in sorted(os.listdir(symbolic_obj_dir)):
            if not filename.endswith(".pkl"):
                continue

            stem = os.path.splitext(filename)[0]
            # filenames are like: <experiment_name>_<interval>.pkl
            try:
                interval_str = stem.rsplit("_", 1)[1]   # take the last underscore piece
                inference_interval = int(interval_str)
            except (IndexError, ValueError):
                print(f"Skipping (can't parse interval): {filename}")
                continue

            symbolic_path = os.path.join(symbolic_obj_dir, filename)
            print(f"→ Running inference for interval {inference_interval}: {symbolic_path}")

            factor_dict_flat = genetic_inference(
                symbolic_path=symbolic_path,
                inference_save_path='/finance_ML/user_home/zhanghaohan/bit/cryptolib_um/backtest_scripts/junk_path',
                symbolic_variable_name='some_exp',
                combined_factors_dict=combined_factor_dict,  # <-- you already have this
                close_price_dict=close_price_dict,          # <-- and this
                interval=inference_interval,
            )




            factor_name = os.path.splitext(filename)[0]
            print(factor_name)
            # print(file_path)

            # with open(file_path, "rb") as f:
            #     factor_dict_flat = pickle.load(f)

            # Flattened -> nested {timestamp: {variety: value}}, with exclusions
            nested_dict = defaultdict(dict)
            for (timestamp, variety), value in factor_dict_flat.items():
                nested_dict[timestamp][variety] = value
            nested_dict = dict(nested_dict)

            for top_bot_param in [0.02,0.05,0.1]:
                for transaction_fee_param in [0.00,0.0002,0.001]: 
                    for interval_param in [30,60,90,120,280,210,240]:

                        print(
                            f"\n🔄 Running backtest for factor: '{factor_name}', "
                            f"Top/Bottom: {top_bot_param}, Fee: {transaction_fee_param}, "
                            f"Interval: {interval_param}..."
                        )



                        returned_data = run_variety_pnl_backtest_no_carry_w_fr(
                            factor_dict=nested_dict,
                            close_price_dict=close_price_dict,
                            direction="min",
                            top_bottom_pct=top_bot_param,
                            transaction_fee_pct=transaction_fee_param,
                            factor_name=factor_name,
                            trade_interval=interval_param,
                            inference_interval=inference_interval,
                            short_exposure=1.0,
                            initial_cash=1000,
                            verbose=False,
                            save_files=False,
                            base_save_dir='...',
                            funding_events=funding_events,
                            pdf_pages=pdf  
                    )


    # In[ ]:




