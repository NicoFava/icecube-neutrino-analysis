import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import time
import datetime
from scipy.optimize import minimize, root_scalar
from scipy.stats import chi2
from tqdm import tqdm

# --- Configuration & Targets ---
sources_to_analyze = {
    "TXS 0506+056":       {"RA": 77.358,   "Dec": 5.693},
    "NGC 1068 (M77)":     {"RA": 40.669,   "Dec": -0.013},
}

# --- Data Loading ---
def load_icecube_data(folder_path):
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
    mask = (df[dec_col] >= target_dec - band_width) & (df[dec_col] <= target_dec + band_width)
    return df[mask].copy()

# --- Physics & Likelihood Functions ---
def calculate_angular_distance_rad(ra1_rad, dec1_rad, ra2_rad, dec2_rad):
    a = np.sin((dec2_rad - dec1_rad)/2.0)**2 + \
        np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin((ra2_rad - ra1_rad)/2.0)**2
    return 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))

def fit_unbinned_likelihood(ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val):
    N = len(ra_rad)
    dist_rad = calculate_angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad)
    
    norm_factor = 1.0 / (2.0 * np.pi * angerr_rad**2)
    S_val = norm_factor * np.exp(- (dist_rad**2) / (2.0 * angerr_rad**2))
    
    def nll(ns_arr):
        ns = ns_arr[0]
        P = (ns / N) * S_val + (1.0 - ns / N) * B_val
        P = np.clip(P, 1e-50, None)
        return -np.sum(np.log(P))
    
    nll_zero = nll([0.0])
    res = minimize(nll, x0=[1.0], bounds=[(0.0, N)], method='L-BFGS-B')
    best_ns = res.x[0]
    nll_best = res.fun
    
    TS = 2.0 * (nll_zero - nll_best)
    if TS < 0 or best_ns < 1e-3:
        TS, best_ns = 0.0, 0.0
        
    return best_ns, TS, nll_best, S_val

def run_unbinned_analysis(df_band, target_ra, target_dec, angerr_col, n_scrambles):
    real_ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    angerr_rad = np.radians(df_band[angerr_col].values)
    t_ra_rad = np.radians(target_ra)
    t_dec_rad = np.radians(target_dec)
    
    dec_min, dec_max = np.min(dec_rad), np.max(dec_rad)
    solid_angle = 2.0 * np.pi * (np.sin(dec_max) - np.sin(dec_min))
    B_val = 1.0 / solid_angle
    N = len(real_ra_rad)
    
    # 1. VALUTAZIONE DATI REALI
    print("\nFitting observed data...")
    real_ns, real_TS, real_nll_best, real_S_val = fit_unbinned_likelihood(
        real_ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val
    )
    
    # --- PUNTO 1: LIKELIHOOD SCAN (Estrazione errori asimmetrici +1 sigma / -1 sigma) ---
    def get_nll_scan(ns_val):
        P = (ns_val / N) * real_S_val + (1.0 - ns_val / N) * B_val
        P = np.clip(P, 1e-50, None)
        return -np.sum(np.log(P))

    # Funzione q(ns) - 1.0 di cui trovare gli zeri (intersezioni per il 68% C.L.)
    def q_s_func(ns_val):
        return 2.0 * (get_nll_scan(ns_val) - real_nll_best) - 1.0

    s_inf, s_sup = 0.0, real_ns
    
    # Ricerca del limite inferiore (s_inf)
    if real_ns > 0 and q_s_func(0.0) >= 0:
        res_down = root_scalar(q_s_func, bracket=[0.0, real_ns])
        if res_down.converged: s_inf = res_down.root
            
    # Ricerca del limite superiore (s_sup)
    up_bracket = real_ns + 10.0
    while q_s_func(up_bracket) < 0: 
        up_bracket += 10.0
    res_up = root_scalar(q_s_func, bracket=[real_ns, up_bracket])
    if res_up.converged: s_sup = res_up.root

    # Array per tracciare la curva di scan
    ns_scan_arr = np.linspace(0, s_sup * 1.5, 100)
    qs_scan_arr = np.array([2.0 * (get_nll_scan(n) - real_nll_best) for n in ns_scan_arr])

    print(f"-> Ottimizzazione completata: {real_ns:.2f} [+{s_sup-real_ns:.2f} / -{real_ns-s_inf:.2f}], TS = {real_TS:.4f}")
    
    # 2. VALUTAZIONE FONDO (SCRAMBLING)
    print(f"\nGenerando {n_scrambles} cieli casuali...")
    start_time = time.time()
    
    bg_TS = np.zeros(n_scrambles)
    
    for i in tqdm(range(n_scrambles), desc="Scrambling", colour="green"):
        sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi, size=N)
        _, sim_ts, _, _ = fit_unbinned_likelihood(
            sim_ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_val
        )
        bg_TS[i] = sim_ts
        
    elapsed_time = time.time() - start_time
    print(f"\nScrambling completato in {elapsed_time:.1f} sec ({n_scrambles/elapsed_time:.1f} fits/sec).")
    
    fluctuations = np.sum(bg_TS >= real_TS)
    p_value = fluctuations / n_scrambles
    
    return p_value, real_ns, s_inf, s_sup, real_TS, bg_TS, fluctuations, ns_scan_arr, qs_scan_arr

# --- Plotting ---
def plot_likelihood_scan(ns_scan_arr, qs_scan_arr, best_ns, s_inf, s_sup, target_name):
    """Traccia la parabola del Profile Likelihood Ratio per stimare gli errori."""
    plt.figure(figsize=(8, 6))
    plt.plot(ns_scan_arr, qs_scan_arr, 'k-', lw=2, label=r'$-2 \ln \Lambda(n_s)$')
    plt.axhline(1.0, color='red', linestyle='--', label='68% C.L. (TS = 1)')
    plt.axvline(best_ns, color='blue', linestyle='-', label=rf'$\hat{{n}}_s$ = {best_ns:.2f}')
    
    if s_inf > 0:
        plt.axvline(s_inf, color='royalblue', linestyle=':', label=f'$s_{{inf}}$ = {s_inf:.2f}')
    else:
        plt.axvline(0, color='royalblue', linestyle=':', label='Limite fisico ($s_{inf}=0$)')
        
    plt.axvline(s_sup, color='royalblue', linestyle=':', label=f'$s_{{sup}}$ = {s_sup:.2f}')
    
    plt.xlabel('Numero di eventi di segnale ($n_s$)', fontsize=12)
    plt.ylabel('Test Statistic $q(n_s)$', fontsize=12)
    plt.title(f'Profile Likelihood Scan: {target_name}', fontsize=14)
    
    plt.ylim(0, max(4.0, max(qs_scan_arr)*1.05))
    plt.xlim(0, max(ns_scan_arr))
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig('results/figures/05_likelihood_scan.png', dpi=300)
    plt.close()
    print("-> Plot '05_likelihood_scan.png' saved successfully.")

def plot_ts_distribution(bg_TS, real_TS, p_value, target_name, n_scrambles):
    """Traccia la distribuzione del fondo sovrapponendo il Teorema di Wilks."""
    plt.figure(figsize=(10, 6))
    
    nonzero_bg = bg_TS[bg_TS > 0.01]
    n_zeros = len(bg_TS) - len(nonzero_bg)
    
    # PUNTO 3: Sovrapposizione Teorema di Wilks. 
    # Usando density=True, l'istogramma dei TS>0 si normalizza a 1,
    # diventando direttamente confrontabile con la PDF della Chi-Quadro.
    plt.hist(nonzero_bg, bins=50, density=True, color='royalblue', alpha=0.7, edgecolor='black', 
             label=f'Fondo Simulato TS > 0 (n={len(nonzero_bg)})')
             
    # Costruzione della curva teorica (Chi-Quadro con 1 grado di libertà)
    x_vals = np.linspace(0.1, max(15.0, max(nonzero_bg)), 200)
    y_vals = chi2.pdf(x_vals, df=1)
    plt.plot(x_vals, y_vals, 'r-', lw=2, label=r'Teorema di Wilks ($\chi^2_1$)')
    plt.axvline(real_TS, color='darkred', linestyle='dashed', linewidth=2, 
                label=f'Observed TS = {real_TS:.2f}')
    
    plt.xlabel('Test Statistic (TS)', fontsize=12)
    plt.ylabel('Densità di Probabilità (Log Scale)', fontsize=12)
    plt.yscale('log')
    
    p_str = f"P-value = {p_value:.2e}" if p_value > 0 else f"P-value < {1/n_scrambles:.2e}"
    plt.title(f'Distribuzione della Test Statistic per {target_name}\n({p_str} | Zero-TS fits: {n_zeros})', fontsize=14)
    
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig('results/figures/05_pvalue_unbinned_likelihood.png', dpi=300)
    plt.close()
    print("-> Plot '05_pvalue_unbinned_likelihood.png' saved successfully.")

# --- File Logging ---
def log_analysis_results(filepath, target_name, n_scrambles, real_ns, s_inf, s_sup, real_ts, fluctuations, p_value):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    p_val_str = f"{p_value:.2e}" if p_value > 0 else f"<{1/n_scrambles:.2e}"
    err_down = real_ns - s_inf
    err_up = s_sup - real_ns
    
    log_entry = (
        f"[{timestamp}] Method: Unbinned ML | Target: {target_name:<16} | "
        f"Scrambles: {n_scrambles:<8} | "
        f"Est. Signal: {real_ns:.2f} +{err_up:.2f} -{err_down:.2f} | TS: {real_ts:>8.4f} | "
        f"Fluctuations: {fluctuations:<6} | P-value: {p_val_str}\n"
    )
    
    with open(filepath, 'a') as f:
        f.write(log_entry)

def main():
    os.makedirs('results/figures', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    tracks_folder = "data/raw/dataverse_tracks/events/" 
    print("Loading data...")
    df_tracks = load_icecube_data(tracks_folder)
    
    if df_tracks.empty: return
    angerr_col = 'AngErr[deg]' 
    if angerr_col not in df_tracks.columns: return

    source = "NGC 1068 (M77)"
    ra_source = sources_to_analyze[source]["RA"]
    dec_source = sources_to_analyze[source]["Dec"]
    band_width = 5.0
    n_scrambles = 100000

    df_band = filter_declination_band(df_tracks, dec_source, band_width)

    p_val, real_ns, s_inf, s_sup, real_TS, bg_TS, fluctuations, ns_scan, qs_scan = run_unbinned_analysis(
        df_band, ra_source, dec_source, angerr_col, n_scrambles
    )

    print(f"\n--- RESULTS ---")
    print(f"Target: {source}")
    print(f"Estimated Signal (n_s): {real_ns:.2f} [+{s_sup-real_ns:.2f} / -{real_ns-s_inf:.2f}]")
    print(f"Observed TS: {real_TS:.4f}")
    
    log_filepath = "results/analysis_log.txt"
    log_analysis_results(log_filepath, source, n_scrambles, real_ns, s_inf, s_sup, real_TS, fluctuations, p_val)

    plot_likelihood_scan(ns_scan, qs_scan, real_ns, s_inf, s_sup, source)
    plot_ts_distribution(bg_TS, real_TS, p_val, source, n_scrambles)

if __name__ == "__main__":
    main()