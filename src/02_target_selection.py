import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import healpy as hp
import matplotlib.patheffects as pe

sources_to_analyze = {
    "TXS 0506+056":       {"RA": 77.358,   "Dec": 5.693},
    "NGC 1068 (M77)":     {"RA": 40.669,   "Dec": -0.013},
    #"Markarian 421":      {"RA": 166.113,  "Dec": 38.208},
    #"Markarian 501":      {"RA": 253.467,  "Dec": 39.760},
    #"M87 (Virgo A)":      {"RA": 187.705,  "Dec": 12.391},
    #"Centaurus A":        {"RA": 201.365,  "Dec": -43.019},
    #"Fornax A":           {"RA": 50.673,   "Dec": -37.208},
    #"NGC 253":            {"RA": 11.887,   "Dec": -25.288},
    #"M82":                {"RA": 148.969,  "Dec": 69.679},
    #"M83":                {"RA": 204.253,  "Dec": -29.865},
    #"Crab Nebula":        {"RA": 83.633,   "Dec": 22.014},
    #"Vela SNR":           {"RA": 128.400,  "Dec": -45.180},
    #"Cassiopeia A":       {"RA": 350.850,  "Dec": 58.815},
    #"Cygnus X-1":         {"RA": 299.590,  "Dec": 35.201},
    #"SS 433":             {"RA": 287.956,  "Dec": 4.982},
    #"Sagittarius A*":     {"RA": 266.416,  "Dec": -29.007},
    #"LMC":                {"RA": 80.893,   "Dec": -69.756},
    #"SMC":                {"RA": 13.186,   "Dec": -72.828}
}

def load_icecube_data(folder_path):
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    df_list = []
    for filepath in all_files:
        print(f"Loading data from: {filepath}")
        with open(filepath, 'r') as f:
            first_line = f.readline()
            header = first_line.replace('#', '').split()
        df = pd.read_csv(filepath, sep=r'\s+', names=header, skiprows=1)
        cols_to_check = ['run', 'event', 'subevent']
        if all(col in df.columns for col in cols_to_check):
            df = df.drop_duplicates(subset=cols_to_check)
        df_list.append(df)
    if not df_list:
        return pd.DataFrame()
    full_df = pd.concat(df_list, ignore_index=True)
    return full_df

def load_hese_data(filepath):
    print(f"Loading HESE data from: {filepath}")
    df_hese = pd.read_csv(filepath)
    df_hese['RA[deg]'] = np.degrees(df_hese['ra'])
    df_hese['Dec[deg]'] = np.degrees(df_hese['dec'])
    df_hese['log10(E/GeV)'] = np.log10(df_hese['energy'])
    return df_hese

def plot_skymap_tracks(df, sources=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    # ===== FIRST SUBPLOT: Full Sky =====
    sc1 = ax1.scatter(df_sorted['RA[deg]'], df_sorted['Dec[deg]'], 
                      c=df_sorted['log10(E/GeV)'], 
                      s=1, alpha=0.5, cmap='turbo')
    
    # Highlight the analysis declination band
    ax1.axhspan(-3, 5, color='royalblue', alpha=0.18, label='Analysis band: -3° to +5° in Dec')
    
    ax1.set_title('Spatial Distribution of Events (Full Sky)', fontsize=14)
    ax1.set_xlabel('Right Ascension (degrees)', fontsize=12)
    ax1.set_ylabel('Declination (degrees)', fontsize=12)
    ax1.set_xlim(0, 360)
    ax1.set_ylim(-90, 90)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    cbar1 = plt.colorbar(sc1, ax=ax1, pad=0.02)
    cbar1.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)

    if sources:
        colors_sources = ['#1f77b4', '#ff7f0e']
        for i, (name, coords) in enumerate(sources.items()):
            color = colors_sources[i % len(colors_sources)]
            ax1.scatter(coords["RA"], coords["Dec"], marker='*', s=200, 
                       color=color, edgecolor='black', linewidths=0.8, label=name)
        
        ax1.legend(bbox_to_anchor=(0.99, 0.99), loc='upper right', 
                  fontsize='medium', title='Sources / Analysis', framealpha=0.95, 
                  borderpad=1.2, labelspacing=0.8)
    
    # ===== SECOND SUBPLOT: Zoom on NGC 1068 =====
    ra_min, ra_max = 20, 60
    dec_min, dec_max = -3, 5
    
    mask_zoom = (df_sorted['RA[deg]'] >= ra_min) & (df_sorted['RA[deg]'] <= ra_max) & \
                (df_sorted['Dec[deg]'] >= dec_min) & (df_sorted['Dec[deg]'] <= dec_max)
    df_zoom = df_sorted[mask_zoom]
    
    sc2 = ax2.scatter(df_zoom['RA[deg]'], df_zoom['Dec[deg]'], 
                      c=df_zoom['log10(E/GeV)'], 
                      s=2, alpha=0.6, cmap='turbo')
    
    ax2.set_title('Zoom: NGC 1068 Analysis Region', fontsize=14)
    ax2.set_xlabel('Right Ascension (degrees)', fontsize=12)
    ax2.set_ylabel('Declination (degrees)', fontsize=12)
    ax2.set_xlim(ra_min, ra_max)
    ax2.set_ylim(dec_min, dec_max)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    cbar2 = plt.colorbar(sc2, ax=ax2, pad=0.02)
    cbar2.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    # Plot NGC 1068 on zoomed region
    if sources:
        ngc_coords = sources.get("NGC 1068 (M77)")
        if ngc_coords:
            ax2.scatter(ngc_coords["RA"], ngc_coords["Dec"], marker='*', s=250, 
                       color='#ff7f0e', edgecolor='black', linewidths=0.8, label='NGC 1068 (M77)')
            ax2.legend(loc='upper right', fontsize='medium', framealpha=0.95, borderpad=1.2)
    
    plt.tight_layout()
    plt.savefig('results/figures/02_skymap_events_With_Two_sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_skymap_events_With_Two_sources.png' saved successfully.")

def plot_healpy_skymap_tracks(df, sources=None):
    plt.figure(figsize=(10, 7))

    theta = np.pi/2 - np.radians(df['Dec[deg]'])
    phi = np.radians(df['RA[deg]'])

    nside = 64
    npix = hp.nside2npix(nside)
    pixel_indices = hp.ang2pix(nside, theta, phi)
    map_counts = np.bincount(pixel_indices, minlength=npix).astype(float)
    
    map_counts[map_counts == 0] = hp.UNSEEN
    valid_pixels = map_counts != hp.UNSEEN
    map_counts[valid_pixels] = np.log10(map_counts[valid_pixels])

    hp.mollview(map_counts,
                title='Tracks Density Map (HEALPix Mollweide Projection)',
                unit=r'$\log_{10}(\mathrm{Counts / Pixel})$',
                cmap='viridis',
                coord=['C'],
                rot=(180, 0, 0),
                margins=(0.02, 0.02, 0.02, 0.02))

    hp.graticule(dpar=30, dmer=30, color='gray', alpha=0.5)

    if sources:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (name, coords) in enumerate(sources.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {name}"
            
            s_theta = np.pi/2 - np.radians(coords["Dec"])
            s_phi = np.radians(coords["RA"])
            
            hp.projscatter(s_theta, s_phi, marker='*', s=450, color=color,
                           edgecolors='black', linewidths=0.6, label=label_text)
            
            hp.projtext(s_theta, s_phi, str(num_id), 
                        color='black', fontsize=8, fontweight='bold',
                        ha='center', va='center',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
            
        plt.legend(bbox_to_anchor=(1.10, 1), loc='upper left', 
                   fontsize='small', title="Sources", framealpha=0.9)

    plt.savefig('results/figures/02_healpy_skymap_tracks_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_healpy_skymap_tracks_With_Sources.png' saved successfully.")

def plot_skymap_hese(df, sources=None):
    plt.figure(figsize=(12, 6))
    
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    sc = plt.scatter(df_sorted['RA[deg]'], df_sorted['Dec[deg]'], 
                     c=df_sorted['log10(E/GeV)'], 
                     s=20, alpha=0.9, cmap='turbo')
    
    plt.title('Spatial Distribution of HESE Events (J2000 Skymap)', fontsize=14)
    plt.xlabel('Right Ascension (degrees)', fontsize=12)
    plt.ylabel('Declination (degrees)', fontsize=12)
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    cbar = plt.colorbar(sc, pad=0.02)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    if sources:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (name, coords) in enumerate(sources.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {name}"
            
            plt.scatter(coords["RA"], coords["Dec"], marker='*', s=350, 
                        color=color, edgecolor='black', linewidths=0.8, label=label_text)
            
            plt.text(coords["RA"], coords["Dec"], str(num_id), 
                     color='black', fontsize=8, fontweight='bold',
                     ha='center', va='center',
                     path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
        
        plt.legend(bbox_to_anchor=(1.25, 1), loc='upper left', 
                   fontsize='small', title="Sources", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig('results/figures/02_skymap_hese_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_skymap_hese_With_Sources.png' saved successfully.")

def plot_healpy_skymap_hese(df, sources=None):
    plt.figure(figsize=(12, 7))
    
    theta = np.pi/2 - np.radians(df['Dec[deg]'])
    phi = np.radians(df['RA[deg]'])
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    nside = 16 
    empty_map = np.full(hp.nside2npix(nside), hp.UNSEEN)
    
    hp.mollview(empty_map, 
                title='HESE Events (HEALPix Mollweide Projection)', 
                cbar=False, 
                coord=['C'],     
                rot=(180, 0, 0), 
                notext=True,
                margins=(0.02, 0.02, 0.02, 0.02))
    
    hp.graticule(dpar=30, dmer=30, color='gray', alpha=0.5)
    
    sc = hp.projscatter(theta, phi, c=df_sorted['log10(E/GeV)'], cmap='turbo', 
                        s=40, alpha=0.9, edgecolors='black', linewidths=0.5)
    
    if sources:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (name, coords) in enumerate(sources.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {name}"
            
            s_theta = np.pi/2 - np.radians(coords["Dec"])
            s_phi = np.radians(coords["RA"])
            
            hp.projscatter(s_theta, s_phi, marker='*', s=450, color=color,
                           edgecolors='black', linewidths=0.8, label=label_text)
            
            hp.projtext(s_theta, s_phi, str(num_id), 
                        color='black', fontsize=8, fontweight='bold',
                        ha='center', va='center',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
            
        plt.legend(bbox_to_anchor=(1.10, 1), loc='upper left', 
                   fontsize='small', title="Sources", framealpha=0.9)

    ax = plt.gca()
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', shrink=0.6, pad=0.05)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    plt.savefig('results/figures/02_healpy_skymap_hese_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_healpy_skymap_hese_With_Sources.png' saved successfully.")

def plot_angular_excess_rigorous(df, source_name, source_ra, source_dec, max_radius_deg=10, bins=25):
    """
    Calculates and plots the squared angular distance (Theta^2) distribution
    to quantitatively search for an excess around a specific source.
    Uses the Declination Band method for data-driven background estimation.
    """
    print(f"\nQuantitative analysis (Dec-Band Background) for {source_name}...")
    
    # 1. Distances from the source
    ra_s = np.radians(source_ra)
    dec_s = np.radians(source_dec)
    ra_ev = np.radians(df['RA[deg]'].values)
    dec_ev = np.radians(df['Dec[deg]'].values)
    
    cos_theta = np.sin(dec_s) * np.sin(dec_ev) + \
                np.cos(dec_s) * np.cos(dec_ev) * np.cos(ra_s - ra_ev)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    
    delta_psi_deg = np.degrees(np.arccos(cos_theta))
    
    # Events in the Signal Region
    mask_signal = delta_psi_deg <= max_radius_deg
    distances_deg = delta_psi_deg[mask_signal]
    theta_squared = distances_deg ** 2
    
    # 2. Plot the signal histogram
    plt.figure(figsize=(9, 6))
    counts, bin_edges, _ = plt.hist(theta_squared, bins=bins, range=(0, max_radius_deg**2),
                                    histtype='step', color='navy', linewidth=2.5,
                                    label='IceCube Data (Signal Region)')
    
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    plt.errorbar(bin_centers, counts, yerr=np.sqrt(counts), fmt='none', ecolor='navy', capsize=3)
    
    # 3. DATA-DRIVEN BACKGROUND ESTIMATION (Declination Band)
    # Take events with similar Dec, but different RA (outside a safety radius)
    dec_band_mask = np.abs(df['Dec[deg]'] - source_dec) <= max_radius_deg
    
    # To avoid geometric distortion near the poles for RA, we use the angular distance
    # We consider "Off-Source" everything in the dec-band but distant > max_radius_deg from the source
    off_source_mask = dec_band_mask & (delta_psi_deg > max_radius_deg)
    df_bg = df[off_source_mask]
    
    # Density calculation (Off-Source Area)
    # The area of a spherical band (Dec between d1 and d2) is 2 * pi * (sin(d2) - sin(d1)) steradians
    # Subtract the source circle area: 2 * pi * (1 - cos(theta_max))
    d1_rad = np.radians(source_dec - max_radius_deg)
    d2_rad = np.radians(source_dec + max_radius_deg)
    
    band_area_sr = 2 * np.pi * (np.sin(d2_rad) - np.sin(d1_rad))
    source_area_sr = 2 * np.pi * (1 - np.cos(np.radians(max_radius_deg)))
    off_source_area_sr = band_area_sr - source_area_sr
    
    # Event density per steradian in the background band
    bg_density_sr = len(df_bg) / off_source_area_sr
    
    # 4. Spread the expected background over the plot bins
    # The area of a ring in delta_psi goes from r1 to r2
    bg_expected = []
    for i in range(len(bin_edges)-1):
        # Convert bin edges (which are in square degrees) to angles in radians
        r1_deg = np.sqrt(bin_edges[i])
        r2_deg = np.sqrt(bin_edges[i+1])
        r1_rad = np.radians(r1_deg)
        r2_rad = np.radians(r2_deg)
        
        # Solid area of the bin (ring): 2*pi*(cos(r1) - cos(r2))
        bin_area_sr = 2 * np.pi * (np.cos(r1_rad) - np.cos(r2_rad))
        bg_expected.append(bg_density_sr * bin_area_sr)
    
    bg_expected = np.array(bg_expected)
    
    # Draw the theoretical background
    plt.step(bin_centers, bg_expected, where='mid', color='red', linestyle='--', 
             linewidth=2, label='Expected Background (Dec-Band Method)')
    
    # Highlight the excess
    plt.fill_between(bin_centers, bg_expected, counts, where=(counts > bg_expected),
                     color='orange', alpha=0.3, label='Observed Excess', step='mid')

    # Aesthetics
    plt.title(f'Morphological Signal Analysis: {source_name}', fontsize=16, pad=15)
    plt.xlabel(r'Squared Angular Distance, $\Delta\Psi^2$ [deg$^2$]', fontsize=14)
    plt.ylabel('Number of Events', fontsize=14)
    plt.xlim(0, max_radius_deg**2)
    plt.legend(fontsize=12, framealpha=1)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    safe_name = source_name.replace(" ", "_").replace("*", "star").replace("+", "plus")
    filename = f'results/figures/02_theta2_rigorous_{safe_name}.png'
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"-> Quantitative plot saved in '{filename}'.")

def main():
    os.makedirs('results/figures', exist_ok=True)
    
    tracks_folder = "data/raw/dataverse_tracks/events/"
    hese_file = "data/raw/dataverse_hese/data.csv" 
    
    print("\n--- Step 1: Ingestion & Data Exploration ---")
    df_tracks = load_icecube_data(tracks_folder)
    df_hese = load_hese_data(hese_file)
    
    source = "NGC 1068 (M77)"
    ra = sources_to_analyze[source]["RA"]
    dec = sources_to_analyze[source]["Dec"]
    # plot_angular_excess_rigorous(df_tracks, source, ra, dec, max_radius_deg=8, bins=30)
    plot_skymap_tracks(df_tracks, sources=sources_to_analyze)
    plot_healpy_skymap_tracks(df_tracks, sources=sources_to_analyze)
    plot_skymap_hese(df_hese, sources=sources_to_analyze)
    plot_healpy_skymap_hese(df_hese, sources=sources_to_analyze)
    pass

if __name__ == "__main__":
    main()