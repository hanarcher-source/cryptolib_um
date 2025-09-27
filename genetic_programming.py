from gplearn.genetic import SymbolicTransformer
import numpy as np
import pandas as pd
import os
import pickle
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.stats import pearsonr





def genetic_factor_combine(intervals,save_expr_dir,symbolic_obj_dir,combined_factors_dict,symbolic_variable_name,close_price_dict):

    for interval in intervals:
        print(f"\n🚀 Starting GP for interval {interval} minutes")

        X_list, y_list = [], []

        for (timestamp, variety), factor_dict in combined_factors_dict.items():
        # for (timestamp, variety), factor_dict in tqdm(combined_factors_dict.items(), desc="Iterating factor dict"):
            t0 = int(timestamp)
            t1 = t0 + interval * 60 * 1000

            # Check if prices exist
            if (t0, variety) not in close_price_dict or (t1, variety) not in close_price_dict:
                continue

            close_t0 = close_price_dict[(t0, variety)]
            close_t1 = close_price_dict[(t1, variety)]

            # Check for NaNs in price
            if pd.isna(close_t0) or pd.isna(close_t1):
                continue

            # Extract feature vector
            x = list(factor_dict.values())

            # Check for NaNs in features
            if any(pd.isna(v) for v in x):
                continue

            # Compute return and store
            y = (close_t1 - close_t0) / close_t0
            X_list.append(x)
            y_list.append(y)

        print(f"📦 Collected {len(X_list)} samples for interval {interval}")

        # Fit GP
        X = np.array(X_list)
        y = np.array(y_list)

        symbolic = SymbolicTransformer(
            generations=5,
            population_size=1000,
            init_depth=(1,4),
            n_components=3,
            function_set=['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv', 'max', 'min'],
            p_crossover=0.4,
            p_subtree_mutation=0.01,
            p_hoist_mutation=0,
            p_point_mutation=0.01,
            p_point_replace=0.4,
            verbose=1
        )

        symbolic.fit(X, y)

        # Rank expressions
        expr_data = []
        for i, program in enumerate(symbolic._programs[-1]):
            expr_data.append({
                "feature_index": i,
                "expression": str(program),
                "fitness": program.fitness_
            })

        expr_df = pd.DataFrame(expr_data)
        expr_df_sorted = expr_df.sort_values(by="fitness", ascending=False).reset_index(drop=True)

        # Save result
        expr_path = os.path.join(save_expr_dir, f"{symbolic_variable_name}_{interval}.txt")
        with open(expr_path, "w") as f:
            for i, row in expr_df_sorted.iterrows():
                f.write(f"gp_feature_{row['feature_index']} = {row['expression']}, fitness = {row['fitness']:.6f}\n")

        print(f"✅ Saved expressions for interval {interval} → {expr_path}")

        # Save symbolic object
        
        symbolic_obj_path = os.path.join(symbolic_obj_dir, f"{symbolic_variable_name}_{interval}.pkl")
        with open(symbolic_obj_path, "wb") as f:
            pickle.dump(symbolic, f)

        print(f"🧠 Saved symbolic object for interval {interval} → {symbolic_obj_path}")
        
        
        


def genetic_inference(symbolic_path,inference_save_path,symbolic_variable_name,combined_factors_dict,close_price_dict,interval):
 


    # Load best symbolic expression
    with open(symbolic_path, "rb") as f:
        symbolic = pickle.load(f)
    best_program = max(symbolic._programs[-1], key=lambda p: p.fitness_)
    # Build dataset
    X_list, y_list, T0_list, variety_list = [], [], [], []
    for (timestamp, variety), factor_dict in tqdm(combined_factors_dict.items(), desc=f"Building dataset for interval {interval}"):
        t0 = int(timestamp)
        t1 = t0 + interval * 60 * 1000

        if (t0, variety) not in close_price_dict or (t1, variety) not in close_price_dict:
            continue

        close_t0 = close_price_dict[(t0, variety)]
        close_t1 = close_price_dict[(t1, variety)]

        if pd.isna(close_t0) or pd.isna(close_t1):
            continue

        x = list(factor_dict.values())
        if any(pd.isna(v) for v in x):
            continue



        X_list.append(x)

        T0_list.append(t0)
        variety_list.append(variety)

    # Batch inference
    X_array = np.array(X_list)
    inference_value_batch = best_program.execute(X_array)

    # Save factor values to dict
    inferred_factor_dict = {
        (t0, variety): pred
        for t0, variety, pred in zip(T0_list, variety_list, inference_value_batch)
    }

    # Save the inferred factor dictionary
    program_index = symbolic._programs[-1].index(best_program)
    save_path = os.path.join(inference_save_path, f"{symbolic_variable_name}_{interval}_{program_index}.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(inferred_factor_dict, f)
    print(f"💾 Saved inferred factor to {save_path}")
    
    return inferred_factor_dict

