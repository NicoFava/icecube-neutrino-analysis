import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import healpy as hp
import matplotlib.patheffects as pe

sorgenti_da_analizzare = {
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

def plot_skymap_tracks(df, sorgenti=None):
    plt.figure(figsize=(12, 6))
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    sc = plt.scatter(df_sorted['RA[deg]'], df_sorted['Dec[deg]'], 
                     c=df_sorted['log10(E/GeV)'], 
                     s=1, alpha=0.5, cmap='turbo')
    
    plt.title('Spatial Distribution of Events (J2000 Skymap)', fontsize=14)
    plt.xlabel('Right Ascension (degrees)', fontsize=12)
    plt.ylabel('Declination (degrees)', fontsize=12)
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    cbar = plt.colorbar(sc, pad=0.02)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)

    if sorgenti:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (nome, coords) in enumerate(sorgenti.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {nome}"
            
            plt.scatter(coords["RA"], coords["Dec"], marker='*', s=350, 
                        color=color, edgecolor='black', linewidths=0.8, label=label_text)
            
            plt.text(coords["RA"], coords["Dec"], str(num_id), 
                     color='black', fontsize=8, fontweight='bold',
                     ha='center', va='center',
                     path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
        
        plt.legend(bbox_to_anchor=(1.25, 1), loc='upper left', 
                   fontsize='small', title="Sorgenti", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig('results/figures/02_skymap_events_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_skymap_events_With_Sources.png' saved successfully.")

def plot_healpy_skymap_tracks(df, sorgenti=None):
    plt.figure(figsize=(12, 7))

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

    if sorgenti:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (nome, coords) in enumerate(sorgenti.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {nome}"
            
            s_theta = np.pi/2 - np.radians(coords["Dec"])
            s_phi = np.radians(coords["RA"])
            
            hp.projscatter(s_theta, s_phi, marker='*', s=450, color=color,
                           edgecolors='black', linewidths=0.6, label=label_text)
            
            hp.projtext(s_theta, s_phi, str(num_id), 
                        color='black', fontsize=8, fontweight='bold',
                        ha='center', va='center',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
            
        plt.legend(bbox_to_anchor=(1.10, 1), loc='upper left', 
                   fontsize='small', title="Sorgenti", framealpha=0.9)

    plt.savefig('results/figures/02_healpy_skymap_tracks_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_healpy_skymap_tracks_With_Sources.png' saved successfully.")

def plot_skymap_hese(df, sorgenti=None):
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
    
    if sorgenti:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (nome, coords) in enumerate(sorgenti.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {nome}"
            
            plt.scatter(coords["RA"], coords["Dec"], marker='*', s=350, 
                        color=color, edgecolor='black', linewidths=0.8, label=label_text)
            
            plt.text(coords["RA"], coords["Dec"], str(num_id), 
                     color='black', fontsize=8, fontweight='bold',
                     ha='center', va='center',
                     path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
        
        plt.legend(bbox_to_anchor=(1.25, 1), loc='upper left', 
                   fontsize='small', title="Sorgenti", framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig('results/figures/02_skymap_hese_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_skymap_hese_With_Sources.png' saved successfully.")

def plot_healpy_skymap_hese(df, sorgenti=None):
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
    
    if sorgenti:
        cmap = plt.get_cmap('tab20')
        colors = cmap.colors
        
        for i, (nome, coords) in enumerate(sorgenti.items()):
            num_id = i + 1
            color = colors[i % len(colors)]
            label_text = f"{num_id} - {nome}"
            
            s_theta = np.pi/2 - np.radians(coords["Dec"])
            s_phi = np.radians(coords["RA"])
            
            hp.projscatter(s_theta, s_phi, marker='*', s=450, color=color,
                           edgecolors='black', linewidths=0.8, label=label_text)
            
            hp.projtext(s_theta, s_phi, str(num_id), 
                        color='black', fontsize=8, fontweight='bold',
                        ha='center', va='center',
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="white")])
            
        plt.legend(bbox_to_anchor=(1.10, 1), loc='upper left', 
                   fontsize='small', title="Sorgenti", framealpha=0.9)

    ax = plt.gca()
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', shrink=0.6, pad=0.05)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    plt.savefig('results/figures/02_healpy_skymap_hese_With_Sources.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '02_healpy_skymap_hese_With_Sources.png' saved successfully.")

def main():
    os.makedirs('results/figures', exist_ok=True)
    
    tracks_folder = "data/raw/dataverse_tracks/events/"
    hese_file = "data/raw/dataverse_hese/data.csv" 
    
    print("\n--- Step 1: Ingestion & Data Exploration ---")
    df_tracks = load_icecube_data(tracks_folder)
    df_hese = load_hese_data(hese_file)
    
    plot_skymap_tracks(df_tracks, sorgenti=sorgenti_da_analizzare)
    plot_healpy_skymap_tracks(df_tracks, sorgenti=sorgenti_da_analizzare)
    plot_skymap_hese(df_hese, sorgenti=sorgenti_da_analizzare)
    plot_healpy_skymap_hese(df_hese, sorgenti=sorgenti_da_analizzare)
    pass

if __name__ == "__main__":
    main()