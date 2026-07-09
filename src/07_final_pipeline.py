"""
07_final_pipeline_spatial.py

Complete analysis pipeline for IceCube Neutrino Data targeting NGC 1068.
Generates all presentation-ready plots and a final text report summarizing
results, conditions, and physical assumptions.

NOTE: This version implements a strictly SPATIAL unbinned likelihood. 
Energy weighting is deliberately omitted and left as a future improvement.

Author: Nicolò Favagrossa
Project: IceCube Neutrino Analysis
"""

import os
import glob
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, root_scalar
from scipy.stats import norm
from tqdm import tqdm

# ==========================================
# CONFIGURATION & PARAMETERS
# ==========================================
TARGET_NAME = "NGC 1068 (M77)"
TARGET_RA = 40.669
TARGET_DEC = -0.013

# Asymmetric declination band based on IceCube's 2022 NGC 1068 analysis
MIN_DEC = -3.0        # Declination band lower limit (degrees)
MAX_DEC = 5.0         # Declination band upper limit (degrees)

N_SCRAMBLES = 10000    # Number of background simulations (set to 5000-10000 for final run)

DATA_FOLDER = "data/raw/dataverse_tracks/events/"
OUTPUT_DIR = "results/final_presentation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 1. DATA LOADING & FILTERING
# ==========================================
def load_and_filter_data(folder_path, min_dec, max_dec):
    print("-> Loading dataset...")
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    df_list = []
    
    for filepath in all_files:
        with open(filepath, 'r') as f:
            header = f.readline().replace('#', '').split()
        df = pd.read_csv(filepath, sep=r'\s+', names=header, skiprows=1)
        df = df.drop_duplicates(subset=['run', 'event', 'subevent'])
        df_list.append(df)
        
    full_df = pd.concat(df_list, ignore_index=True)
    
    # Filter Asymmetric Declination Band
    print(f"-> Filtering declination band: [{min_dec}, {max_dec}] degrees...")
    mask = (full_df['Dec[deg]'] >= min_dec) & (full_df['Dec[deg]'] <= max_dec)
    df_band = full_df[mask].copy()
    
    return full_df, df_band

def angular_distance_rad(ra1, dec1, ra2, dec2):
    """Haversine formula for angular distance on a sphere (inputs in radians)."""
    a = np.sin((dec2 - dec1)/2.0)**2 + np.cos(dec1)*np.cos(dec2)*np.sin((ra2 - ra1)/2.0)**2
    return 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))

# ==========================================
# 2. EXPLORATORY PLOTS
# ==========================================
def plot_skymap_zoom(df_band, t_ra, t_dec, min_dec, max_dec):
    print("-> Generating Zoomed Skymap plot...")
    plt.figure(figsize=(8, 6))
    
    ra_vals = df_band['RA[deg]'].values
    dec_vals = df_band['Dec[deg]'].values

    energy_col = None
    if 'log10(E/GeV)' in df_band.columns:
        energy_col = 'log10(E/GeV)'
    elif 'energy' in df_band.columns:
        energy_col = 'energy'

    if energy_col is not None:
        energy_vals = df_band[energy_col].values
        scatter = plt.scatter(
            ra_vals,
            dec_vals,
            c=energy_vals,
            s=1,
            cmap='viridis',
            alpha=0.35,
            label='Background Events'
        )
        cbar = plt.colorbar(scatter, pad=0.02)
        cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$' if energy_col == 'log10(E/GeV)' else 'Energy', fontsize=10)
    else:
        plt.scatter(ra_vals, dec_vals, s=1, color='gray', alpha=0.3, label='Background Events')
    
    # Highlight Source
    plt.plot(t_ra, t_dec, 'r*', markersize=15, markeredgecolor='black', label=TARGET_NAME)
    
    plt.xlim(t_ra - 15, t_ra + 15)
    plt.ylim(min_dec, max_dec)
    plt.xlabel('Right Ascension [deg]', fontsize=12)
    plt.ylabel('Declination [deg]', fontsize=12)
    plt.title(f'Event Distribution around {TARGET_NAME}', fontsize=14)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_skymap_zoom.png", dpi=300)
    plt.close()

def plot_theta2_distribution(df_band, t_ra, t_dec):
    print("-> Generating Theta^2 Distribution plot...")
    ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    t_ra_rad, t_dec_rad = np.radians(t_ra), np.radians(t_dec)
    
    dist_deg = np.degrees(angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad))
    theta2 = dist_deg**2
    
    plt.figure(figsize=(8, 6))
    bins = np.linspace(0, 10, 40)
    plt.hist(theta2, bins=bins, color='royalblue', edgecolor='black', alpha=0.7)
    
    plt.xlabel(r'Angular Distance Squared $\Delta\Psi^2$ [deg$^2$]', fontsize=12)
    plt.ylabel('Number of Events', fontsize=12)
    plt.title(f'Spatial Event Accumulation: {TARGET_NAME}', fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_theta2_distribution.png", dpi=300)
    plt.close()

def plot_declination_distribution(full_df, min_dec, max_dec):
    """
    Generates a histogram of the global declination distribution.
    Highlights the selected narrow declination band to visually justify
    the local uniform background assumption.
    """
    print("-> Generating Global Declination Distribution plot (Slide 3)...")
    plt.figure(figsize=(9, 5))
    
    dec_vals = full_df['Dec[deg]'].values
    
    # Plot global distribution
    counts, bins, patches = plt.hist(dec_vals, bins=100, color='lightgray', edgecolor='gray', alpha=0.7, label='All Sky Events')
    
    # Highlight the chosen declination band
    plt.axvspan(min_dec, max_dec, color='royalblue', alpha=0.3, label=f'Analysis Band [{min_dec}$^\\circ$, {max_dec}$^\\circ$]')
    
    plt.axvline(TARGET_DEC, color='red', linestyle='--', linewidth=2, label=f'{TARGET_NAME} (Dec: {TARGET_DEC:.2f}$^\\circ$)')
    
    plt.xlabel('Declination [deg]', fontsize=12)
    plt.ylabel('Number of Events', fontsize=12)
    plt.title('Global Track Events Density vs Declination', fontsize=14)
    plt.xlim(-90, 90)
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/00_global_declination_band.png", dpi=300)
    plt.close()


def plot_binned_counting_experiment(df_band, t_ra, t_dec, n_scrambles=5000, search_radius_deg=1.5):
    """
    SLIDE 5: Performs a simple Binned Counting Experiment using RA Scrambling.
    Counts events within a fixed radius and compares to randomized skies.
    Demonstrates the logic of data-driven background estimation before 
    introducing the Unbinned Likelihood.
    """
    print(f"-> Generating Binned Counting Experiment plot (Slide 5)...")
    
    ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    t_ra_rad = np.radians(t_ra)
    t_dec_rad = np.radians(t_dec)
    search_radius_rad = np.radians(search_radius_deg)
    
    # 1. Real Observed Count
    dist_rad = angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad)
    real_count = np.sum(dist_rad <= search_radius_rad)
    
    # 2. Simulated Background Counts (Scrambling)
    sim_counts = np.zeros(n_scrambles)
    for i in range(n_scrambles):
        sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi, size=len(ra_rad))
        sim_dist = angular_distance_rad(sim_ra_rad, dec_rad, t_ra_rad, t_dec_rad)
        sim_counts[i] = np.sum(sim_dist <= search_radius_rad)
    
    p_value = np.sum(sim_counts >= real_count) / n_scrambles
    
    # Print results summary
    mean_bkg = np.mean(sim_counts)
    std_bkg = np.std(sim_counts)
    significance = norm.isf(p_value) if p_value > 0 else norm.isf(1/n_scrambles)
    
    print(f"\n{'='*60}")
    print(f"BINNED COUNTING EXPERIMENT RESULTS (Search Radius: {search_radius_deg}°)")
    print(f"{'='*60}")
    print(f"Simulated Background Skies   : {n_scrambles}")
    print(f"Observed Event Count          : {real_count}")
    print(f"Expected Background (mean)    : {mean_bkg:.2f} ± {std_bkg:.2f}")
    print(f"Excess Events                 : {real_count - mean_bkg:.2f}")
    print(f"P-value (Data ≥ Observed)    : {p_value:.4e}")
    print(f"Equivalent Significance       : ~{significance:.2f} σ")
    print(f"{'='*60}\n")
    
    # Plotting
    plt.figure(figsize=(9, 6))
    
    # Histogram of background expectations (discrete counts)
    bin_min = min(np.min(sim_counts), real_count) - 5
    bin_max = max(np.max(sim_counts), real_count) + 1.5
    bins = np.arange(bin_min, bin_max, 2)
    plt.hist(sim_counts, bins=bins, color='royalblue', edgecolor='black', alpha=0.7, 
             label=f'Expected Bkg (Mean: {np.mean(sim_counts):.2f})', density=False)
    
    # Real observed count
    plt.axvline(real_count, color='red', linestyle='dashed', linewidth=2, 
                label=f'Observed Count = {real_count}')
    
    plt.xlabel(f'Number of Events within {search_radius_deg}$^\\circ$', fontsize=12)
    plt.ylabel('Number of Simulated Skies', fontsize=12)
    # Formatting p-value in scientific notation
    p_str = f"P-value = {p_value:.2e}" if p_value > 0 else f"P-value < {1/n_scrambles:.2e}"
    plt.title(f'Counting Experiment for {TARGET_NAME}\n({p_str})')

    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plt.savefig(f"{OUTPUT_DIR}/02b_binned_scrambling_counting.png", dpi=300)
    plt.close()


# ==========================================
# 3. UNBINNED MAXIMUM LIKELIHOOD CORE
# ==========================================
def fit_likelihood(ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_spatial_val):
    """
    Performs purely spatial Unbinned Maximum Likelihood fitting.
    Energy weights have been explicitly removed to prioritize pedagogical clarity.
    """
    N = len(ra_rad)
    
    # Safety clip for angular error: minimum 0.2 degrees (as per IceCube DR2 specs)
    # to avoid division by zero in the spatial PDF normalization factor
    angerr_rad = np.clip(angerr_rad, np.radians(0.2), None)
    
    dist_rad = angular_distance_rad(ra_rad, dec_rad, t_ra_rad, t_dec_rad)
    
    # Spatial PDF (Symmetric 2D Gaussian)
    norm_factor = 1.0 / (2.0 * np.pi * angerr_rad**2)
    S_spatial = norm_factor * np.exp(- (dist_rad**2) / (2.0 * angerr_rad**2))
    
    # The total probabilities are now purely spatial
    S_tot = S_spatial
    B_tot = np.ones(N) * B_spatial_val
    
    # Negative Log-Likelihood Function (parameterized on signal fraction f)
    def nll(f_arr):
        f = f_arr[0]
        P = f * S_tot + (1.0 - f) * B_tot
        P = np.clip(P, 1e-15, None) 
        return -np.sum(np.log(P))
    
    nll_zero = nll([0.0])
    res = minimize(nll, x0=[1e-5], bounds=[(0.0, 0.05)], method='L-BFGS-B')
    
    best_ns = res.x[0] * N
    nll_best = res.fun
    TS = 2.0 * (nll_zero - nll_best)
    
    if TS < 0.01 or best_ns < 1e-3:
        TS, best_ns = 0.0, 0.0
        
    return best_ns, TS, nll_best, S_tot, B_tot

def get_errors_and_scan(N, S_tot, B_tot, real_nll_best, real_ns):
    def get_nll_scan(ns_val):
        f = ns_val / N
        P = f * S_tot + (1.0 - f) * B_tot
        P = np.clip(P, 1e-15, None)
        return -np.sum(np.log(P))

    # Generic objective function parameterized on Delta TS
    def q_s_func(ns_val, delta_ts):
        return 2.0 * (get_nll_scan(ns_val) - real_nll_best) - delta_ts

    def find_limits(delta_ts):
        s_inf, s_sup = 0.0, real_ns
        if real_ns > 0.1:
            if q_s_func(0.0, delta_ts) >= 0:
                res_down = root_scalar(lambda x: q_s_func(x, delta_ts), bracket=[0.0, real_ns])
                if res_down.converged: s_inf = res_down.root
            up_bracket = real_ns + 5.0
            while q_s_func(up_bracket, delta_ts) < 0: up_bracket += 10.0
            res_up = root_scalar(lambda x: q_s_func(x, delta_ts), bracket=[real_ns, up_bracket])
            if res_up.converged: s_sup = res_up.root
        else:
            up_bracket = 1.0
            while q_s_func(up_bracket, delta_ts) < 0: up_bracket += 5.0
            res_up = root_scalar(lambda x: q_s_func(x, delta_ts), bracket=[0.0, up_bracket])
            if res_up.converged: s_sup = res_up.root
        return s_inf, s_sup

    # Calculate limits for 1 sigma (Delta TS = 1) and 2 sigma (Delta TS = 4)
    s_inf_1s, s_sup_1s = find_limits(1.0)
    s_inf_2s, s_sup_2s = find_limits(4.0)

    scan_max = max(s_sup_2s * 1.5, 120.0)
    ns_scan_arr = np.linspace(0, scan_max, 100)
    qs_scan_arr = np.array([2.0 * (get_nll_scan(n) - real_nll_best) for n in ns_scan_arr])
    
    return (s_inf_1s, s_sup_1s, s_inf_2s, s_sup_2s), ns_scan_arr, qs_scan_arr

# ==========================================
# 4. PLOTTING LIKELIHOOD RESULTS
# ==========================================
def plot_likelihood_scan(ns_arr, qs_arr, best_ns, limits_tuple):
    print("-> Generating Likelihood Scan plot with Confidence Levels...")
    s_inf_1s, s_sup_1s, s_inf_2s, s_sup_2s = limits_tuple
    
    plt.figure(figsize=(9, 6))
    plt.plot(ns_arr, qs_arr, 'k-', lw=2, label=r'$-2 \ln \Lambda(n_s)$')
    
    # Statistical threshold lines
    plt.axhline(1.0, color='red', linestyle='--', label=r'68.27% C.L. ($\Delta$TS = 1, $1\sigma$)')
    plt.axhline(4.0, color='orange', linestyle='--', label=r'95.45% C.L. ($\Delta$TS = 4, $2\sigma$)')
    
    # Best Fit and calculated limits
    plt.axvline(best_ns, color='blue', linestyle='-', label=rf'Best Fit $\hat{{n}}_s$ = {best_ns:.2f}')
    
    if best_ns > 0.1:
        plt.axvspan(s_inf_1s, s_sup_1s, color='royalblue', alpha=0.15, label=f'$1\\sigma$ Interval: [{s_inf_1s:.1f}, {s_sup_1s:.1f}]')
        plt.plot([s_inf_2s, s_sup_2s], [4.0, 4.0], 'o', color='darkorange', label=f'$2\\sigma$ Limits: [{s_inf_2s:.1f}, {s_sup_2s:.1f}]')
    else:
        plt.axvline(s_sup_1s, color='royalblue', linestyle=':', label=f'Upper Limit $1\\sigma$ = {s_sup_1s:.1f}')
        plt.axvline(s_sup_2s, color='orange', linestyle=':', label=f'Upper Limit $2\\sigma$ = {s_sup_2s:.1f}')
        
    # Injecting the True Value from IceCube Science Paper (2022)
    # The published best-fit is ~79 events with an asymmetric error of -20 / +22
    plt.axvspan(79 - 20, 79 + 22, color='green', alpha=0.12, hatch='//', label=r'IceCube (2022) $\hat{n}_s = 79_{-20}^{+22}$')
    
    plt.xlabel(r'Number of Signal Events ($n_s$)', fontsize=14)
    plt.ylabel(r'Profile Likelihood Ratio $q(n_s)$', fontsize=14)
    plt.title(f'Spatial Likelihood Estimation for {TARGET_NAME}', fontsize=16)
    plt.ylim(0, max(6.0, max(qs_arr)*1.05))
    plt.xlim(0, max(ns_arr))
    
    plt.legend(loc='upper right', fontsize=11, frameon=True, edgecolor='black', framealpha=0.9)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_likelihood_scan.png", dpi=300)
    plt.close()

def plot_ts_distribution(bg_TS, real_TS, p_value):
    print("-> Generating Scrambled Test Statistic Distribution plot...")
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filtriamo i TS > 0 per il grafico, altrimenti il bin a 0 schiaccerebbe la scala
    nonzero_bg = bg_TS[bg_TS > 0.01]
    
    if len(nonzero_bg) > 0:
        # Rimosso density=True: ora l'istogramma mostra i conteggi assoluti
        ax.hist(nonzero_bg, bins=40, color='#2980b9', alpha=0.7, edgecolor='black', 
                 label=r'Simulated Background ($TS > 0$)')
    
    ax.axvline(real_TS, color='#c0392b', linestyle='--', linewidth=2.5, 
                label=f'Observed TS = {real_TS:.2f}')
    
    ax.set_xlabel('Test Statistic (TS)', fontsize=18)
    # Asse Y aggiornato ai conteggi
    ax.set_ylabel('Number of Simulated Trials', fontsize=18)
    ax.set_yscale('log')
    
    # Titolo pulito, senza il conteggio dei fit a zero
    p_str = f"P-value = {p_value:.2e}" if p_value > 0 else f"Local P-value < {1/len(bg_TS):.2e}"
    ax.set_title(f'Data-Driven Background TS Distribution\n({p_str})', fontsize=20, pad=15)
    
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.legend(fontsize=14, frameon=True, shadow=True, fancybox=True)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_ts_distribution.png", dpi=300)
    plt.close()

# ==========================================
# 5. REPORT GENERATOR
# ==========================================
def write_final_report(N_tot, best_ns, limits_tuple, real_TS, p_value, n_fluctuations):
    print("-> Writing Final Presentation Report...")
    s_inf_1s, s_sup_1s, s_inf_2s, s_sup_2s = limits_tuple
    
    filepath = f"{OUTPUT_DIR}/05_final_report.txt"
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Calculate Gaussian significance (1-sided)
    significance = norm.isf(p_value) if p_value > 0 else norm.isf(1/N_SCRAMBLES)
    
    report_content = f"""
====================================================================
               ICECUBE NEUTRINO ANALYSIS - FINAL REPORT
====================================================================
Date Generated : {timestamp}
Target Source  : {TARGET_NAME}
Coordinates    : RA = {TARGET_RA} deg, Dec = {TARGET_DEC} deg
====================================================================

[1] DATASET INFORMATION
--------------------------------------------------------------------
- Search Window (Declination Band): [{MIN_DEC} , {MAX_DEC}] degrees
- Total background events in band : {N_tot} events
- Analysis Type                   : Purely Spatial Unbinned Maximum Likelihood

[2] PHYSICAL ASSUMPTIONS & CONDITIONS 
--------------------------------------------------------------------
1. Local Background Uniformity: 
   The background is assumed uniform in Right Ascension within the 
   narrow asymmetric declination band, allowing the use of data scrambling.
2. Spatial PDF: 
   Modeled as a 2D symmetric Gaussian utilizing the event-by-event 
   angular uncertainty (AngErr). A hard lower bound of 0.2 deg is applied
   to prevent computational singularities.
3. Energy Weighting (Future Improvement): 
   To prioritize pedagogical clarity and robustness of the statistical 
   framework, the energy component of the likelihood is not included in 
   this baseline analysis. Incorporating energy through 5D IRFs or 
   data-driven proxies remains a slated future improvement.

[3] FINAL RESULTS (SPATIAL ONLY)
--------------------------------------------------------------------
Estimated Signal Events (n_s) : {best_ns:.2f}
68.27% C.L. (1 sigma) Limits  : [{s_inf_1s:.2f}, {s_sup_1s:.2f}]
95.45% C.L. (2 sigma) Limits  : [{s_inf_2s:.2f}, {s_sup_2s:.2f}]
Asymmetric 1-sigma Errors     : +{s_sup_1s - best_ns:.2f} / -{best_ns - s_inf_1s:.2f}

Observed Test Statistic (TS)  : {real_TS:.4f}

[4] STATISTICAL SIGNIFICANCE (SCRAMBLING)
--------------------------------------------------------------------
Simulated Background Skies    : {N_SCRAMBLES}
Fluctuations (Sim TS >= Obs)  : {n_fluctuations}
Local P-Value                 : {p_value:.2e}
Equivalent Significance       : ~{significance:.2f} sigma

====================================================================
END OF REPORT. Graphs saved in: {OUTPUT_DIR}/
====================================================================
"""
    with open(filepath, 'w') as f:
        f.write(report_content)
    print(f"-> Report successfully saved to {filepath}")

# ==========================================
# MAIN EXECUTION
# ==========================================
def main():
    print(f"Starting Final Pipeline for {TARGET_NAME}...")
    start_total = time.time()
    
    # 1. Load Data
    full_df, df_band = load_and_filter_data(DATA_FOLDER, MIN_DEC, MAX_DEC)
    
    if df_band.empty:
        print("ERROR: No data found. Check your file paths!")
        return

    # Extract arrays
    ra_rad = np.radians(df_band['RA[deg]'].values)
    dec_rad = np.radians(df_band['Dec[deg]'].values)
    angerr_rad = np.radians(df_band['AngErr[deg]'].values)
    
    t_ra_rad = np.radians(TARGET_RA)
    t_dec_rad = np.radians(TARGET_DEC)
    
    B_spatial_val = 1.0 / (2.0 * np.pi * (np.sin(np.max(dec_rad)) - np.sin(np.min(dec_rad))))
    N = len(ra_rad)
    
    plot_declination_distribution(full_df, MIN_DEC, MAX_DEC)

    plot_skymap_zoom(df_band, TARGET_RA, TARGET_DEC, MIN_DEC, MAX_DEC)
    plot_theta2_distribution(df_band, TARGET_RA, TARGET_DEC)
    
    # plot_binned_counting_experiment(df_band, TARGET_RA, TARGET_DEC, N_SCRAMBLES, search_radius_deg=2.0)

    # ---------------------------------------------------------
    # Likelihood Core (Slide 6)
    # ---------------------------------------------------------
    
    print("\n-> Fitting Observed Data (Purely Spatial Unbinned ML)...")
    best_ns, real_TS, nll_best, S_tot, B_tot = fit_likelihood(
        ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_spatial_val)
    
    limits_tuple, ns_scan, qs_scan = get_errors_and_scan(N, S_tot, B_tot, nll_best, best_ns)
    
    plot_likelihood_scan(ns_scan, qs_scan, best_ns, limits_tuple)
    
    print(f"   Result: ns = {best_ns:.2f}, TS = {real_TS:.4f}")

    # 4. Scrambling for Significance
    print(f"\n-> Simulating {N_SCRAMBLES} background skies (Scrambling for TS)...")
    bg_TS = np.zeros(N_SCRAMBLES)
    
    for i in tqdm(range(N_SCRAMBLES), desc="Scrambling Data", colour="green"):
        sim_ra_rad = np.random.uniform(0.0, 2.0 * np.pi, size=N)
        _, sim_ts, _, _, _ = fit_likelihood(
            sim_ra_rad, dec_rad, angerr_rad, t_ra_rad, t_dec_rad, B_spatial_val)
        bg_TS[i] = sim_ts
        
    n_fluctuations = np.sum(bg_TS >= real_TS)
    p_value = n_fluctuations / N_SCRAMBLES
    
    # Extra Statistical Check (Optional for presentation)
    plot_ts_distribution(bg_TS, real_TS, p_value)

    # 5. Export Report
    write_final_report(N, best_ns, limits_tuple, real_TS, p_value, n_fluctuations)
    
    total_time = time.time() - start_total
    print(f"\nPipeline completed in {total_time:.1f} seconds.")
    print(f"All files are ready in: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()