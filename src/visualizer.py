import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import json
import warnings

warnings.filterwarnings("ignore")

def load_data(results_path):
    print("Loading data into Pandas DataFrame...")
    data = []
    with open(results_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
            
    df = pd.DataFrame([
        {
            'H': d['metrics']['Hurst_Exp'], 
            'S': d['metrics']['Holder_Exp'], 
            'Model': d.get('Label', d.get('model_used', d.get('model', 'Unknown'))),
            'temp': d.get('temp', 0.0),
            'prompt_type': d.get('prompt_type', 'continue'),
            'domain': d.get('domain', 'unknown')
        } for d in data
    ])
    
    print(f"Total raw rows found in file: {len(df)}")
    
    # Drop rows if the math completely failed (NaNs)
    df = df.dropna(subset=['H', 'S'])
    
    # OPTIMIZATION 1: Vectorized Type Determination
    # np.select is exponentially faster than df.apply for checking conditions
    conditions = [
        df['Model'] == 'Human',
        df['Model'].str.lower().str.contains('it|instruct', na=False) | (df['prompt_type'] != 'continue')
    ]
    choices = ['Human', 'IT']
    df['Type'] = np.select(conditions, choices, default='PT')
    
    df['temp'] = pd.to_numeric(df['temp'], errors='coerce').fillna(-1)
    
    # OPTIMIZATION 2: Vectorized Log Ratio Calculations
    # Calculate the means and instantly map them to every row as a new column
    human_means = df[df['Type'] == 'Human'].groupby('domain')[['S', 'H']].mean()
    df['human_S'] = df['domain'].map(human_means['S'])
    df['human_H'] = df['domain'].map(human_means['H'])
    
    # Initialize the log ratio columns with NaNs
    df['S_log_ratio'] = np.nan
    df['H_log_ratio'] = np.nan
    
    # Set Human log ratios to exactly 0
    df.loc[df['Type'] == 'Human', ['S_log_ratio', 'H_log_ratio']] = 0.0
    
    # Create a mask for valid LLM rows (positive numbers only to prevent log(negative) crashes)
    valid_mask_S = (df['Type'] != 'Human') & (df['S'] > 0) & (df['human_S'] > 0)
    valid_mask_H = (df['Type'] != 'Human') & (df['H'] > 0) & (df['human_H'] > 0)
    
    # Apply the logarithm math to all valid rows simultaneously 
    df.loc[valid_mask_S, 'S_log_ratio'] = np.log(df.loc[valid_mask_S, 'S'] / df.loc[valid_mask_S, 'human_S'])
    df.loc[valid_mask_H, 'H_log_ratio'] = np.log(df.loc[valid_mask_H, 'H'] / df.loc[valid_mask_H, 'human_H'])
    
    print(f"Successfully processed {len(df)} rows for charting.")
    return df

def replicate_figure_6(df):
    """Replicates Figure 6: Distribution of log-ratios for PT and IT models"""
    print("Generating Figure 6...")
    llm_df = df[df['Type'].isin(['PT', 'IT'])].copy()
    temps = [0.0, 0.5, 1.0]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    sns.set_style("whitegrid")
    
    for i, t in enumerate(temps):
        subset = llm_df[llm_df['temp'] == t]
        
        # CRASH PREVENTION: Check if the subset has valid data before plotting
        if subset.empty or subset['S_log_ratio'].dropna().empty:
            axes[0, i].set_title(f"No Data for temp={t}")
            axes[1, i].set_title(f"No Data for temp={t}")
            continue
            
        # Top row: S log-ratio
        sns.histplot(data=subset, x='S_log_ratio', hue='Type', ax=axes[0, i], 
                     palette={'PT':'#A8D5BA', 'IT':'#4A6A8A'}, stat='density', common_norm=False, bins=40, alpha=0.7)
        axes[0, i].set_title(f"temperature = {t}")
        axes[0, i].set_xlim(-0.2, 0.8)
        
        # Bottom row: H log-ratio
        if not subset['H_log_ratio'].dropna().empty:
            sns.histplot(data=subset, x='H_log_ratio', hue='Type', ax=axes[1, i], 
                         palette={'PT':'#A8D5BA', 'IT':'#4A6A8A'}, stat='density', common_norm=False, bins=40, alpha=0.7)
        axes[1, i].set_title(f"temperature = {t}")
        axes[1, i].set_xlim(-0.1, 0.4)
        
    plt.tight_layout()
    plt.savefig("Fig6_LogRatio_Distributions.png", dpi=300)

def replicate_figure_7(df):
    """Replicates Figure 7: Impact of Prompt Information Density"""
    print("Generating Figure 7...")
    it_df = df[df['Type'] == 'IT'].copy()
    cont_df = df[(df['Type'] == 'PT') & (df['prompt_type'] == 'continue')].copy()
    plot_df = pd.concat([cont_df, it_df])
    
    prompt_order = ['continue', 'cot', 'short keywords', 'keywords', 'summary', 'summary+keywords', 'excerpt']
    x_labels = ['cont', 'cot', 'kw', 'kw+', 'sum', 'sum+', 'exc']
    temps = [0.0, 0.5, 1.0]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    sns.set_style("whitegrid")
    
    for i, t in enumerate(temps):
        subset = plot_df[plot_df['temp'] == t]
        
        if subset.empty or subset['S_log_ratio'].dropna().empty:
            axes[0, i].set_title(f"No Data for temp={t}")
            axes[1, i].set_title(f"No Data for temp={t}")
            continue
            
        sns.boxplot(data=subset, x='prompt_type', y='S_log_ratio', order=prompt_order, ax=axes[0, i], palette="viridis", showfliers=False)
        axes[0, i].set_title(f"temperature = {t}")
        axes[0, i].set_ylabel("S Log Ratio")
        axes[0, i].set_xticklabels(x_labels, rotation=45)
        
        if not subset['H_log_ratio'].dropna().empty:
            sns.boxplot(data=subset, x='prompt_type', y='H_log_ratio', order=prompt_order, ax=axes[1, i], palette="viridis", showfliers=False)
        axes[1, i].set_title(f"temperature = {t}")
        axes[1, i].set_ylabel("H Log Ratio")
        axes[1, i].set_xlabel("Information Density")
        axes[1, i].set_xticklabels(x_labels, rotation=45)
        
    plt.tight_layout()
    plt.savefig("Fig7_Prompting_Impact.png", dpi=300)

def replicate_figure_10(df):
    """Replicates Figure 10: Raw S and H Distributions (Human vs LLM)"""
    print("Generating Figure 10...")
    temps = [0.0, 0.5, 1.0]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    sns.set_style("whitegrid")
    
    for i, t in enumerate(temps):
        human_subset = df[df['Type'] == 'Human'].copy()
        llm_subset = df[(df['Type'] != 'Human') & (df['temp'] == t)].copy()
        
        human_subset['Label'] = 'Human'
        llm_subset['Label'] = 'LLM'
        plot_df = pd.concat([human_subset, llm_subset])
        
        if plot_df.empty or plot_df['S'].dropna().empty:
            axes[0, i].set_title(f"No Data for temp={t}")
            axes[1, i].set_title(f"No Data for temp={t}")
            continue
            
        sns.histplot(data=plot_df, x='S', hue='Label', ax=axes[0, i], 
                     palette={'Human':'#A8D5BA', 'LLM':'#4A6A8A'}, stat='density', common_norm=False, bins=50, alpha=0.7)
        axes[0, i].set_title(f"temperature = {t}")
        axes[0, i].set_xlim(0.3, 0.8)
        
        sns.histplot(data=plot_df, x='H', hue='Label', ax=axes[1, i], 
                     palette={'Human':'#A8D5BA', 'LLM':'#4A6A8A'}, stat='density', common_norm=False, bins=50, alpha=0.7)
        axes[1, i].set_title(f"temperature = {t}")
        axes[1, i].set_xlim(0.5, 0.9)
        
    plt.tight_layout()
    plt.savefig("Fig10_Raw_Distributions.png", dpi=300)

if __name__ == "__main__":
    df = load_data('new_analysis_results.jsonl')
    replicate_figure_6(df)
    replicate_figure_7(df)
    replicate_figure_10(df)
    print("✅ All paper replication visuals successfully saved to your folder!")