import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import time
import datetime
from scipy.optimize import minimize, root_scalar
from scipy.stats import chi2, gaussian_kde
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
    """Calcola la distanza angolare sulla sfera usando la formula dell'Haversine."""
    a = np.sin((dec2_rad - dec1_rad)/2.0)**2 + \
        np.cos(dec1_rad) * np.cos(dec2_rad) * np.sin((ra2_rad - ra1_rad)/2.0)**2
    return 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))

def fit_unbinned_likelihood(ra_rad, dec_rad, angerr_rad, logE, t_ra_rad, t_dec_rad, B_spatial_val):
    """
    Calcola la Maximum Likelihood Unbinned ottimizzata per i Big Data.
    Sostituisce il lentissimo KDE con un'estrazione veloce basata su istogrammi 1D.
    """
    N = len(ra_rad)
    dist_rad = calculate_angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad)
    
    # 1. PDF Spaziale
    norm_factor = 1.0 / (2.0 * np.pi * angerr_rad**2)
    S_spatial = norm_factor * np.exp(- (dist_rad**2) / (2.0 * angerr_rad**2))
    
    # 2. PDF Energia (OTTIMIZZAZIONE: Istogramma invece di KDE)
    # Calcoliamo la PDF dividendo le energie in 50 bin (velocissimo)
    counts, bin_edges = np.histogram(logE, bins=50, density=True)
    # Troviamo in quale bin cade ogni evento
    bin_indices = np.digitize(logE, bin_edges) - 1
    # Protezione per i bordi estremi dell'array
    bin_indices = np.clip(bin_indices, 0, len(counts) - 1)
    
    # Assegniamo la probabilità energetica di fondo a ciascun evento
    B_energy = counts[bin_indices]
    B_energy = np.clip(B_energy, 1e-10, None) # Evitiamo zeri assoluti
    
    # Proxy per lo spettro di segnale (premiamo le alte energie)
    weight_sig = 10**(1.2 * logE)
    S_energy_raw = B_energy * weight_sig
    S_energy = S_energy_raw / np.sum(S_energy_raw) * N  # Normalizzazione
    
    # 3. Probabilità Totali (Spazio x Energia)
    S_tot = S_spatial * S_energy
    B_tot = B_spatial_val * B_energy
    
    # 4. Funzione NLL da minimizzare (frazione di segnale 'f')
    def nll(f_arr):
        f = f_arr[0]
        P = f * S_tot + (1.0 - f) * B_tot
        P = np.clip(P, 1e-15, None) 
        return -np.sum(np.log(P))
    
    nll_zero = nll([0.0])
    
    # Minimizzazione velocissima
    res = minimize(nll, x0=[1e-5], bounds=[(0.0, 0.05)], method='L-BFGS-B')
    
    best_f = res.x[0]
    best_ns = best_f * N
    nll_best = res.fun
    
    TS = 2.0 * (nll_zero - nll_best)
    
    if TS < 0.01 or best_ns < 1e-3:
        TS, best_ns = 0.0, 0.0
        
    return best_ns, TS, nll_best, S_tot, B_tot

def run_unbinned_analysis(df_band, target_ra, target_dec, angerr_col, n_scrambles):
    """Gestisce il fit sui dati reali, l'estrazione degli errori e la simulazione del fondo."""
    real_ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    angerr_rad = np.radians(df_band[angerr_col].values)
    
    # ESTRAZIONE ENERGIA per le PDF energetiche
    logE = df_band['log10(E/GeV)'].values 
    
    t_ra_rad = np.radians(target_ra)
    t_dec_rad = np.radians(target_dec)
    
    # Calcolo del fondo spaziale uniforme nella banda (approssimazione solida)
    dec_min, dec_max = np.min(dec_rad), np.max(dec_rad)
    solid_angle = 2.0 * np.pi * (np.sin(dec_max) - np.sin(dec_min))
    B_spatial_val = 1.0 / solid_angle
    N = len(real_ra_rad)
    
    # 1. VALUTAZIONE DATI REALI
    print("\nFitting observed data...")
    real_ns, real_TS, real_nll_best, S_tot, B_tot = fit_unbinned_likelihood(
        real_ra_rad, dec_rad, angerr_rad, logE, t_ra_rad, t_dec_rad, B_spatial_val
    )
    
    # 2. CALCOLO DEGLI ERRORI (Profile Likelihood Ratio)
    def get_nll_scan(ns_val):
        f = ns_val / N
        P = f * S_tot + (1.0 - f) * B_tot
        P = np.clip(P, 1e-15, None)
        return -np.sum(np.log(P))

    def q_s_func(ns_val):
        return 2.0 * (get_nll_scan(ns_val) - real_nll_best) - 1.0

    s_inf, s_sup = 0.0, real_ns
    
    # Ricerca radici robusta per i limiti al 68% C.L.
    if real_ns > 0.1:
        if q_s_func(0.0) >= 0:
            res_down = root_scalar(q_s_func, bracket=[0.0, real_ns])
            if res_down.converged: s_inf = res_down.root
            
        up_bracket = real_ns + 5.0
        while q_s_func(up_bracket) < 0: up_bracket += 10.0
        res_up = root_scalar(q_s_func, bracket=[real_ns, up_bracket])
        if res_up.converged: s_sup = res_up.root
    else:
        # Se ns=0, calcoliamo direttamente l'Upper Limit (s_sup)
        up_bracket = 1.0
        while q_s_func(up_bracket) < 0: up_bracket += 5.0
        res_up = root_scalar(q_s_func, bracket=[0.0, up_bracket])
        if res_up.converged: s_sup = res_up.root

    scan_max = max(s_sup * 1.5, 5.0)
    ns_scan_arr = np.linspace(0, scan_max, 50)
    qs_scan_arr = np.array([2.0 * (get_nll_scan(n) - real_nll_best) for n in ns_scan_arr])

    print(f"-> Fit completato: ns = {real_ns:.2f} [+{s_sup-real_ns:.2f} / -{real_ns-s_inf:.2f}], TS = {real_TS:.4f}")
    
    # 3. VALUTAZIONE FONDO (SCRAMBLING) per il p-value locale
    print(f"\nGenerando {n_scrambles} cieli casuali...")
    start_time = time.time()
    
    bg_TS = np.zeros(n_scrambles)
    
    for i in tqdm(range(n_scrambles), desc="Scrambling", colour="green"):
        sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi, size=N)
        _, sim_ts, _, _, _ = fit_unbinned_likelihood(
            sim_ra_rad, dec_rad, angerr_rad, logE, t_ra_rad, t_dec_rad, B_spatial_val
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
    plt.axhline(1.0, color='red', linestyle='--', label='68% C.L. ($\Delta$TS = 1)')
    plt.axvline(best_ns, color='blue', linestyle='-', label=rf'$\hat{{n}}_s$ = {best_ns:.2f}')
    
    if s_inf > 0:
        plt.axvline(s_inf, color='royalblue', linestyle=':', label=f'$s_{{inf}}$ = {s_inf:.2f}')
    else:
        plt.axvline(0, color='royalblue', linestyle=':', label='Limite fisico ($s_{inf}=0$)')
        
    plt.axvline(s_sup, color='royalblue', linestyle=':', label=f'$s_{{sup}}$ (Upper Limit) = {s_sup:.2f}')
    
    plt.xlabel('Numero stimato di eventi di segnale ($n_s$)', fontsize=12)
    plt.ylabel('Test Statistic $q(n_s)$', fontsize=12)
    plt.title(f'Profile Likelihood Scan: {target_name}', fontsize=14)
    
    plt.ylim(0, max(4.0, max(qs_scan_arr)*1.05))
    plt.xlim(0, max(ns_scan_arr))
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig('results/figures/06_likelihood_scan.png', dpi=300)
    plt.close()
    print("-> Plot '06_likelihood_scan.png' saved successfully.")

def plot_ts_distribution(bg_TS, real_TS, p_value, target_name, n_scrambles):
    """Traccia la distribuzione del fondo sovrapponendo il Teorema di Wilks."""
    plt.figure(figsize=(10, 6))
    
    nonzero_bg = bg_TS[bg_TS > 0.01]
    n_zeros = len(bg_TS) - len(nonzero_bg)
    
    if len(nonzero_bg) > 0:
        plt.hist(nonzero_bg, bins=50, density=True, color='royalblue', alpha=0.7, edgecolor='black', 
                 label=f'Fondo Simulato TS > 0 (n={len(nonzero_bg)})')
                 
        # Sovrapposizione Teorema di Wilks (Chi-Quadro con 1 DOF)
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
    
    plt.savefig('results/figures/06_pvalue_unbinned_likelihood.png', dpi=300)
    plt.close()
    print("-> Plot '06_pvalue_unbinned_likelihood.png' saved successfully.")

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
    
    if df_tracks.empty: 
        print("Dataset vuoto, controlla il path.")
        return
        
    angerr_col = 'AngErr[deg]' 
    if angerr_col not in df_tracks.columns: 
        print(f"Colonna {angerr_col} mancante!")
        return

    # Parametri configurabili
    source = "NGC 1068 (M77)"
    ra_source = sources_to_analyze[source]["RA"]
    dec_source = sources_to_analyze[source]["Dec"]
    band_width = 5.0
    
    # Numero di scrambling (abbassato a 1000 per i primi test veloci. 
    # Metti a 10000 o 100000 per i risultati del report definitivo!)
    n_scrambles = 1000 

    # Isoliamo la banda di declinazione
    df_band = filter_declination_band(df_tracks, dec_source, band_width)

    # Lanciamo l'analisi
    p_val, real_ns, s_inf, s_sup, real_TS, bg_TS, fluctuations, ns_scan, qs_scan = run_unbinned_analysis(
        df_band, ra_source, dec_source, angerr_col, n_scrambles
    )

    # Stampa dei risultati in console
    print(f"\n--- RESULTS ---")
    print(f"Target: {source}")
    print(f"Estimated Signal (n_s): {real_ns:.2f} [+{s_sup-real_ns:.2f} / -{real_ns-s_inf:.2f}]")
    print(f"Observed TS: {real_TS:.4f}")
    
    # Salvataggio log e plot
    log_filepath = "results/analysis_log.txt"
    log_analysis_results(log_filepath, source, n_scrambles, real_ns, s_inf, s_sup, real_TS, fluctuations, p_val)

    plot_likelihood_scan(ns_scan, qs_scan, real_ns, s_inf, s_sup, source)
    plot_ts_distribution(bg_TS, real_TS, p_val, source, n_scrambles)

if __name__ == "__main__":
    main()