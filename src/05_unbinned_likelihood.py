import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import time
import datetime
from scipy.optimize import minimize
from tqdm import tqdm

# --- Configuration & Targets ---
sources_to_analyze = {
    "TXS 0506+056":       {"RA": 77.358,   "Dec": 5.693},
    "NGC 1068 (M77)":     {"RA": 40.669,   "Dec": -0.013},
    # ... puoi aggiungere le altre sorgenti
}

# --- Data Loading ---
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

# --- Physics & Likelihood Functions ---
def calculate_angular_distance_rad(ra1_rad, dec1_rad, ra2_rad, dec2_rad):
    """Vectorized Haversine formula strictly in radians."""
    a = np.sin((dec2_rad - dec1_rad)/2.0)**2 + \
        np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin((ra2_rad - ra1_rad)/2.0)**2
    return 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))

def fit_unbinned_likelihood(ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val):
    """
    Costruisce e minimizza la Negative Log-Likelihood per trovare ns ottimale.
    Restituisce best_ns e la Test Statistic (TS).
    """
    N = len(ra_rad)
    dist_rad = calculate_angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad)
    
    # PDF Segnale (S_i): Gaussiana 2D spaziale
    norm_factor = 1.0 / (2.0 * np.pi * angerr_rad**2)
    S_val = norm_factor * np.exp(- (dist_rad**2) / (2.0 * angerr_rad**2))
    
    # Negative Log-Likelihood Function
    def nll(ns_arr):
        ns = ns_arr[0]
        # P_i = (ns/N)*S_i + (1 - ns/N)*B_i
        P = (ns / N) * S_val + (1.0 - ns / N) * B_val
        P = np.clip(P, 1e-50, None)  # Previene errori numerici log(0)
        return -np.sum(np.log(P))
    
    # Ipotesi nulla (0 segnali astrofisici)
    nll_zero = nll([0.0])
    
    # Minimizzazione con L-BFGS-B. Bound: ns non può essere negativo né > N
    res = minimize(nll, x0=[1.0], bounds=[(0.0, N)], method='L-BFGS-B')
    best_ns = res.x[0]
    nll_best = res.fun
    
    # Test Statistic (Teorema di Wilks: 2 * Delta Log-Likelihood)
    TS = 2.0 * (nll_zero - nll_best)
    
    # Correzioni numeriche: fluttuazioni infinitesimali sotto lo zero
    if TS < 0 or best_ns < 1e-3:
        TS = 0.0
        best_ns = 0.0
        
    return best_ns, TS

def run_unbinned_analysis(df_band, target_ra, target_dec, angerr_col, n_scrambles):
    """
    Esegue il fit sui dati reali e poi su un loop di cieli randomizzati
    per estrarre il p-value esatto.
    """
    # Conversione iniziale per evitare overhead nel loop
    real_ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    angerr_rad = np.radians(df_band[angerr_col].values)
    t_ra_rad = np.radians(target_ra)
    t_dec_rad = np.radians(target_dec)
    
    # Calcolo densità di fondo (B_i) dalla banda solida
    dec_min = np.min(dec_rad)
    dec_max = np.max(dec_rad)
    solid_angle = 2.0 * np.pi * (np.sin(dec_max) - np.sin(dec_min))
    B_val = 1.0 / solid_angle
    
    # 1. VALUTAZIONE DATI REALI
    print("\nFitting observed data...")
    real_ns, real_TS = fit_unbinned_likelihood(
        real_ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val
    )
    print(f"-> Ottimizzazione completata: {real_ns:.2f} segnali, TS = {real_TS:.4f}")
    
    # 2. VALUTAZIONE FONDO (SCRAMBLING)
    print(f"\nGenerando {n_scrambles} cieli casuali...")
    start_time = time.time()
    
    bg_TS = np.zeros(n_scrambles)
    bg_ns = np.zeros(n_scrambles)
    
    for i in tqdm(range(n_scrambles), desc="Scrambling", colour="green"):
        # Randomizza solo Ascensione Retta per simulare la rotazione terrestre
        sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi, size=len(real_ra_rad))
        
        sim_ns, sim_ts = fit_unbinned_likelihood(
            sim_ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val
        )
        bg_TS[i] = sim_ts
        bg_ns[i] = sim_ns
        
    elapsed_time = time.time() - start_time
    print(f"\nScrambling completato in {elapsed_time:.1f} sec ({n_scrambles/elapsed_time:.1f} fits/sec).")
    
    fluctuations = np.sum(bg_TS >= real_TS)
    p_value = fluctuations / n_scrambles
    
    return p_value, real_ns, real_TS, bg_TS, bg_ns, fluctuations

# --- File Logging ---
def log_analysis_results(filepath, target_name, ra, dec, band, n_scrambles, real_ns, real_ts, fluctuations, p_value):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    p_val_str = f"{p_value:.2e}" if p_value > 0 else f"<{1/n_scrambles:.2e}"
    
    log_entry = (
        f"[{timestamp}] Method: Unbinned ML | Target: {target_name:<16} | RA: {ra:>7.3f} | Dec: {dec:>7.3f} | "
        f"Band: ±{band}° | Scrambles: {n_scrambles:<8} | "
        f"Est. Signal (ns): {real_ns:<8.2f} | TS: {real_ts:>8.4f} | "
        f"Fluctuations: {fluctuations:<6} | P-value: {p_val_str}\n"
    )
    
    with open(filepath, 'a') as f:
        f.write(log_entry)
    print(f"-> Results appended to log file: '{filepath}'")

# --- Plotting ---
def plot_ts_distribution(bg_TS, real_TS, p_value, target_name, n_scrambles):
    plt.figure(figsize=(10, 6))
    
    # Secondo il teorema di Wilks, per n_s = 0, una frazione ~50% delle fluttuazioni darà TS=0.
    # Filtriamo i TS=0 per il plot in scala logaritmica così si vede la chi-quadro.
    nonzero_bg = bg_TS[bg_TS > 0.01]
    n_zeros = len(bg_TS) - len(nonzero_bg)
    
    plt.hist(nonzero_bg, bins=50, color='royalblue', alpha=0.7, edgecolor='black', 
             label=f'Background TS > 0 (n={len(nonzero_bg)})')
             
    plt.axvline(real_TS, color='red', linestyle='dashed', linewidth=2, 
                label=f'Observed TS = {real_TS:.2f}')
    
    plt.xlabel('Test Statistic (TS)', fontsize=12)
    plt.ylabel('Frequency (Log Scale)', fontsize=12)
    plt.yscale('log')
    
    p_str = f"P-value = {p_value:.2e}" if p_value > 0 else f"P-value < {1/n_scrambles:.2e}"
    plt.title(f'Unbinned Likelihood TS Distribution for {target_name}\n({p_str} | Zero-TS fits: {n_zeros})', fontsize=14)
    
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('results/figures/05_pvalue_unbinned_likelihood.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '05_pvalue_unbinned_likelihood.png' saved successfully.")

def main():
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    tracks_folder = "data/raw/dataverse_tracks/events/" 
    print("Loading data...")
    df_tracks = load_icecube_data(tracks_folder)
    
    if df_tracks.empty: return
        
    angerr_col = 'AngErr[deg]' 
    if angerr_col not in df_tracks.columns: return

    # Configuration
    source = "NGC 1068 (M77)"
    ra_source = sources_to_analyze[source]["RA"]
    dec_source = sources_to_analyze[source]["Dec"]
    band_width = 5.0
    
    # Ridotto a 10.000 perché scipy.optimize viene chiamato ad ogni iterazione.
    # Ci metterà un paio di minuti sul tuo computer. Puoi alzarlo a 100k per i run definitivi notturni.
    n_scrambles = 10000 

    print(f"\nAnalyzing target: {source}")
    print("Method: Unbinned Maximum Likelihood (Spatial)")

    df_band = filter_declination_band(df_tracks, dec_source, band_width)
    print(f"Events in band: {len(df_band)}\n")

    p_value, real_ns, real_TS, bg_TS, bg_ns, fluctuations = run_unbinned_analysis(
        df_band, ra_source, dec_source, angerr_col, n_scrambles
    )

    print(f"\n--- RESULTS ---")
    print(f"Target: {source}")
    print(f"Estimated Signal Events (n_s): {real_ns:.2f}")
    print(f"Observed Test Statistic (TS): {real_TS:.4f}")
    print(f"Fluctuations >= Observed: {fluctuations} (out of {n_scrambles})")
    print(f"Local P-Value: {p_value:.2e}" if p_value > 0 else f"Local P-Value: <{1/n_scrambles:.2e}")

    log_filepath = "results/analysis_log.txt"
    log_analysis_results(log_filepath, source, ra_source, dec_source, band_width, n_scrambles, real_ns, real_TS, fluctuations, p_value)

    plot_ts_distribution(bg_TS, real_TS, p_value, source, n_scrambles)

if __name__ == "__main__":
    main()