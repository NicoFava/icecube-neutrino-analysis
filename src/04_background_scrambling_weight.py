import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import time
import datetime
from numba import njit, prange
from tqdm import tqdm

# --- Configuration & Targets ---
sources_to_analyze = {
    "TXS 0506+056":       {"RA": 77.358,   "Dec": 5.693},
    "NGC 1068 (M77)":     {"RA": 40.669,   "Dec": -0.013},
    "Markarian 421":      {"RA": 166.113,  "Dec": 38.208},
    "Markarian 501":      {"RA": 253.467,  "Dec": 39.760},
    "M87 (Virgo A)":      {"RA": 187.705,  "Dec": 12.391},
    "Centaurus A":        {"RA": 201.365,  "Dec": -43.019},
    "Fornax A":           {"RA": 50.673,   "Dec": -37.208},
    "NGC 253":            {"RA": 11.887,   "Dec": -25.288},
    "M82":                {"RA": 148.969,  "Dec": 69.679},
    "M83":                {"RA": 204.253,  "Dec": -29.865},
    "Crab Nebula":        {"RA": 83.633,   "Dec": 22.014},
    "Vela SNR":           {"RA": 128.400,  "Dec": -45.180},
    "Cassiopeia A":       {"RA": 350.850,  "Dec": 58.815},
    "Cygnus X-1":         {"RA": 299.590,  "Dec": 35.201},
    "SS 433":             {"RA": 287.956,  "Dec": 4.982},
    "Sagittarius A*":     {"RA": 266.416,  "Dec": -29.007},
    "LMC":                {"RA": 80.893,   "Dec": -69.756},
    "SMC":                {"RA": 13.186,   "Dec": -72.828}
}

# --- Data Loading & Pre-processing ---
def load_icecube_data(folder_path):
    """Loads and concatenates CSV data, removing duplicates."""
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    df_list = []
    
    for filepath in all_files:
        with open(filepath, 'r') as f:
            first_line = f.readline()
            header = first_line.replace('#', '').split()
            
        df = pd.read_csv(filepath, sep=r'\s+', names=header, skiprows=1)
        cols_to_check = ['run', 'event', 'subevent']
        if all(col in df.columns for col in cols_to_check):
            df = df.drop_duplicates(subset=cols_to_check)
        df_list.append(df)
        
    return pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()

def filter_declination_band(df, target_dec, band_width=5.0, dec_col='Dec[deg]'):
    """Isolates events within a specific declination band."""
    mask = (df[dec_col] >= target_dec - band_width) & (df[dec_col] <= target_dec + band_width)
    return df[mask].copy()

# --- Physics & Statistics Functions ---
def angular_distance(ra1, dec1, ra2, dec2):
    """Standard vectorized Haversine formula for initial data evaluation."""
    ra1, dec1, ra2, dec2 = map(np.radians, [ra1, dec1, ra2, dec2])
    a = np.sin((dec2 - dec1)/2)**2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1)/2)**2
    c = 2 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return np.degrees(c)

@njit(parallel=True, fastmath=True)
def numba_weighted_scrambling_chunk(fixed_dec_rad, angerr_rad, target_ra_rad, target_dec_rad, chunk_size):
    """
    Core Monte Carlo loop compiled via Numba.
    Instead of a fixed radius, it calculates a 2D Gaussian spatial weight
    based on the angular distance and the specific angular error of each event.
    """
    n_events = len(fixed_dec_rad)
    # Using float64 because we are summing continuous weights, not integer counts
    bg_weights = np.zeros(chunk_size, dtype=np.float64)
    
    cos_target_dec = np.cos(target_dec_rad)
    
    for i in prange(chunk_size):
        total_weight = 0.0
        
        for j in range(n_events):
            sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi)
            
            # Haversine distance in radians
            a = np.sin((fixed_dec_rad[j] - target_dec_rad) / 2.0)**2 + \
                cos_target_dec * np.cos(fixed_dec_rad[j]) * np.sin((sim_ra_rad - target_ra_rad) / 2.0)**2
            c = 2.0 * np.arcsin(np.sqrt(a))
            
            # Spatial Likelihood Weight: W = exp( - dist^2 / (2 * angerr^2) )
            weight = np.exp(- (c**2) / (2.0 * angerr_rad[j]**2))
            
            # Cutoff optimization: Only add if the event is within ~4 sigma
            # This speeds up the code enormously by ignoring completely unrelated events
            if weight > 1e-4:
                total_weight += weight
                
        bg_weights[i] = total_weight
        
    return bg_weights

def calculate_spatial_likelihood(df_band, target_ra, target_dec, angerr_col, n_scrambles=10000, ra_col='RA[deg]', dec_col='Dec[deg]'):
    """
    Evaluates real data using spatial weighting, runs the Numba engine in chunks, 
    and calculates the final p-value based on weight fluctuations.
    """
    real_ra = df_band[ra_col].values
    fixed_dec = df_band[dec_col].values
    real_angerr = df_band[angerr_col].values
    
    # 1. Evaluate REAL DATA (Calculate total weight instead of counting events)
    real_distances = angular_distance(real_ra, fixed_dec, target_ra, target_dec)
    # The (deg/deg)^2 ratio is identical to (rad/rad)^2, so we can use degrees here
    real_weights_array = np.exp(- (real_distances**2) / (2.0 * real_angerr**2))
    
    # Sum only weights > 1e-4 for consistency with the Numba loop
    real_total_weight = np.sum(real_weights_array[real_weights_array > 1e-4])
    print(f"Observed Signal (Total Spatial Weight): {real_total_weight:.4f}")
    
    # Prepare Data for Numba (Strictly Radians)
    fixed_dec_rad = np.radians(fixed_dec)
    angerr_rad = np.radians(real_angerr)
    target_ra_rad = np.radians(target_ra)
    target_dec_rad = np.radians(target_dec)
    
    # 2. Evaluate BACKGROUND (Chunked Numba Engine + tqdm)
    print("Compiling Numba JIT function (first chunk will be slower)...")
    start_time = time.time()
    
    n_chunks = 100 
    if n_scrambles < 100:
        n_chunks = 1 
        
    chunk_size = n_scrambles // n_chunks
    bg_weights = np.zeros(n_scrambles, dtype=np.float64)
    
    for i in tqdm(range(n_chunks), desc="Generating Scrambled Skies", unit="chunk", colour="green"):
        chunk_results = numba_weighted_scrambling_chunk(
            fixed_dec_rad, angerr_rad, target_ra_rad, target_dec_rad, chunk_size
        )
        
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size
        bg_weights[start_idx:end_idx] = chunk_results
    
    elapsed_time = time.time() - start_time
    print(f"\nScrambling completed in {elapsed_time:.2f} seconds.")
    print(f"Processing speed: {n_scrambles / elapsed_time:.0f} skies/second.")
    
    # 3. Calculate P-VALUE and FLUCTUATIONS
    fluctuations = np.sum(bg_weights >= real_total_weight)
    p_value = fluctuations / n_scrambles
    
    if p_value == 0:
        print(f"Warning: No background fluctuations reached the observed weight. P-value < {1/n_scrambles:.2e}")
        
    return p_value, real_total_weight, bg_weights, fluctuations

# --- File Logging ---
def log_analysis_results(filepath, target_name, ra, dec, band, n_scrambles, real_weight, mean_bg, fluctuations, p_value):
    """Appends the results of the current run to a log file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    p_val_str = f"{p_value:.2e}" if p_value > 0 else f"<{1/n_scrambles:.2e}"
    
    log_entry = (
        f"[{timestamp}] Method: Weighted Spatial | Target: {target_name:<16} | RA: {ra:>7.3f} | Dec: {dec:>7.3f} | "
        f"Band: ±{band}° | Scrambles: {n_scrambles:<8} | "
        f"Observed Weight: {real_weight:<8.4f} | Exp BG Weight: {mean_bg:>8.4f} | "
        f"Fluctuations: {fluctuations:<6} | P-value: {p_val_str}\n"
    )
    
    with open(filepath, 'a') as f:
        f.write(log_entry)
    print(f"-> Results appended to log file: '{filepath}'")

# --- Plotting ---
def plot_weight_distribution(bg_weights, real_weight, p_value, target_name, n_scrambles):
    """Plots the continuous histogram of the background weights versus the observed data."""
    plt.figure(figsize=(10, 6))
    
    # Using a continuous binning strategy for float values
    plt.hist(bg_weights, bins=60, color='royalblue', alpha=0.7, edgecolor='black', 
             label=f'Background Expectation ({n_scrambles} Scrambles)')
    
    plt.axvline(real_weight, color='red', linestyle='dashed', linewidth=2, 
                label=f'Observed Weight = {real_weight:.2f}')
    
    plt.xlabel('Sum of Spatial Weights (Signal + Background in Band)')
    plt.ylabel('Frequency (Number of Scrambled Skies)')
    
    p_str = f"P-value = {p_value:.2e}" if p_value > 0 else f"P-value < {1/n_scrambles:.2e}"
    plt.title(f'Spatial Likelihood Experiment for {target_name}\n({p_str})')
    
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('results/figures/04_pvalue_spatial_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '04_pvalue_spatial_distribution.png' saved successfully.")

# --- Main Execution ---
def main():
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    tracks_folder = "data/raw/dataverse_tracks/events/" 
    print("Starting data loading...")
    df_tracks = load_icecube_data(tracks_folder)
    
    if df_tracks.empty:
        print("No data loaded. Please check the file path.")
        return
        
    # --- Check your DataFrame column names! ---
    # Common names: 'AngErr[deg]', 'angerr', 'sigma[deg]'
    angerr_col = 'AngErr[deg]' 
    
    if angerr_col not in df_tracks.columns:
        print(f"ERROR: Column '{angerr_col}' not found. Available columns are:")
        print(df_tracks.columns.tolist())
        return

    # Configuration parameters
    source = "NGC 1068 (M77)"
    ra_source = sources_to_analyze[source]["RA"]
    dec_source = sources_to_analyze[source]["Dec"]
    band_width = 5.0     # degrees
    
    n_scrambles = 100000

    print(f"\nAnalyzing target: {source} (RA: {ra_source}°, Dec: {dec_source}°)")
    print("Method: Weighted Spatial Likelihood (Continuous Gaussian Weights)")

    print(f"Filtering declination band (±{band_width}°)...")
    df_band = filter_declination_band(df_tracks, dec_source, band_width)
    print(f"Events in band: {len(df_band)} (out of {len(df_tracks)} total)\n")

    p_value, real_weight, bg_weights, fluctuations = calculate_spatial_likelihood(
        df_band=df_band, 
        target_ra=ra_source, 
        target_dec=dec_source, 
        angerr_col=angerr_col,
        n_scrambles=n_scrambles
    )
    
    mean_bg = np.mean(bg_weights)

    print(f"\n--- RESULTS ---")
    print(f"Target: {source}")
    print(f"Observed Total Weight: {real_weight:.4f}")
    print(f"Mean Background Expectation: {mean_bg:.4f}")
    print(f"Fluctuations >= Observed: {fluctuations} (out of {n_scrambles} skies)")
    
    if p_value > 0:
        print(f"Local P-Value: {p_value:.2e}")
    else:
        print(f"Local P-Value: <{1/n_scrambles:.2e}")

    print("\nSaving results...")
    log_filepath = "results/analysis_log.txt"
    log_analysis_results(log_filepath, source, ra_source, dec_source, band_width, n_scrambles, real_weight, mean_bg, fluctuations, p_value)

    print("\nGenerating distribution plot...")
    plot_weight_distribution(bg_weights, real_weight, p_value, source, n_scrambles)

if __name__ == "__main__":
    main()