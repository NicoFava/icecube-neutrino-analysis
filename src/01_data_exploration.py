import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import time
from datetime import timedelta
import healpy as hp

def load_icecube_data(folder_path):
    """
    Loads and concatenates all CSV files in the specified directory.
    Safely extracts the header to avoid misalignments.
    """
    # Find all CSV files in the folder
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    df_list = []
    
    for filepath in all_files:
        print(f"Loading data from: {filepath}")
        
        # 1. Manual extraction of the clean header
        with open(filepath, 'r') as f:
            first_line = f.readline()
            header = first_line.replace('#', '').split()
            
        # 2. Loading forcing the extracted names and skipping the first line
        df = pd.read_csv(filepath, sep=r'\s+', names=header, skiprows=1)
        
        # 3. Duplicate handling
        cols_to_check = ['run', 'event', 'subevent']
        if all(col in df.columns for col in cols_to_check):
            df = df.drop_duplicates(subset=cols_to_check)
            
        df_list.append(df)
        
    if not df_list:
        print(f"No CSV files found in {folder_path}.")
        return pd.DataFrame()
        
    # Concatenate all seasons into a single DataFrame
    full_df = pd.concat(df_list, ignore_index=True)
    print(f"-> Total events loaded across all seasons: {len(full_df)}")
    return full_df

def plot_energy_distribution(df):
    """
    Plots the reconstructed muon energy distribution.
    """
    plt.figure(figsize=(8, 5))
    plt.hist(df['log10(E/GeV)'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.title('Reconstructed Muon Energy Distribution', fontsize=14)
    plt.xlabel(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    plt.ylabel('Counts', fontsize=12)
    plt.yscale('log')  # Log scale is usually best for energy spectra
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('results/figures/01_energy_distribution.png', dpi=300)
    plt.close()
    print("-> Plot '01_energy_distribution.png' saved successfully.")

def plot_skymap_tracks(df):
    """
    Generates a scatter plot in equatorial coordinates (RA, Dec)
    with a color gradient based on reconstructed energy.
    """
    plt.figure(figsize=(10, 5))
    
    # Sort data by energy so high-energy points are plotted on top
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    # Create the scatter plot
    sc = plt.scatter(df_sorted['RA[deg]'], df_sorted['Dec[deg]'], 
                     c=df_sorted['log10(E/GeV)'], 
                     s=1,               # Smaller dot size for millions of events
                     alpha=0.5,         # Transparency to show density
                     cmap='turbo')
    
    plt.title('Spatial Distribution of Events (J2000 Skymap)', fontsize=14)
    plt.xlabel('Right Ascension (degrees)', fontsize=12)
    plt.ylabel('Declination (degrees)', fontsize=12)
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Add Colorbar
    cbar = plt.colorbar(sc, pad=0.02)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('results/figures/01_skymap_events.png', dpi=300)
    plt.close()
    print("-> Plot '01_skymap_events.png' saved successfully.")

def plot_healpy_skymap_tracks(df):
    """
    Plots the Tracks dataset using a density map on a HEALPix grid.
    Uses ang2pix and bincount for high-performance handling of millions of events.
    """
    plt.figure(figsize=(10, 6))

    # 1. Convert to radians and colatitude
    theta = np.pi/2 - np.radians(df['Dec[deg]'])
    phi = np.radians(df['RA[deg]'])

    # 2. Define HEALPix resolution (NSIDE)
    # NSIDE=64 means 49,152 pixels of equal area across the sky.
    nside = 64
    npix = hp.nside2npix(nside)

    # 3. Find the exact pixel index for each event
    pixel_indices = hp.ang2pix(nside, theta, phi)

    # 4. Count the number of events in each pixel (creates the density map)
    map_counts = np.bincount(pixel_indices, minlength=npix).astype(float)

    # 5. Mask empty pixels and apply log10 scale
    # The count rate drops by orders of magnitude in the Southern Hemisphere,
    # so a logarithmic scale is mandatory to see the full dynamical range.
    map_counts[map_counts == 0] = hp.UNSEEN
    valid_pixels = map_counts != hp.UNSEEN
    map_counts[valid_pixels] = np.log10(map_counts[valid_pixels])

    # 6. Plot the density map
    hp.mollview(map_counts,
                title='Tracks Density Map (HEALPix Mollweide Projection)',
                unit=r'$\log_{10}(\mathrm{Counts / Pixel})$',
                cmap='viridis',
                coord=['C'],
                rot=(180, 0, 0),
                margins=(0.02, 0.02, 0.02, 0.02))

    hp.graticule(dpar=30, dmer=30, color='gray', alpha=0.5)

    plt.savefig('results/figures/01_healpy_skymap_tracks.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '01_healpy_skymap_tracks.png' saved successfully.")

def plot_skymap_hese(df):
    """
    Generates a scatter plot in equatorial coordinates (RA, Dec)
    with a color gradient based on reconstructed energy.
    """
    plt.figure(figsize=(10, 5))
    
    # Ordiniamo usando la scala logaritmica
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    # Usiamo le colonne convertite in gradi
    sc = plt.scatter(df_sorted['RA[deg]'], df_sorted['Dec[deg]'], 
                     c=df_sorted['log10(E/GeV)'], 
                     s=20,              # Punti più grandi per il campione HESE
                     alpha=0.9,
                     cmap='turbo')
    
    plt.title('Spatial Distribution of HESE Events (J2000 Skymap)', fontsize=14)
    plt.xlabel('Right Ascension (degrees)', fontsize=12)
    plt.ylabel('Declination (degrees)', fontsize=12)
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Aggiungiamo la Colorbar con la label corretta in log10
    cbar = plt.colorbar(sc, pad=0.02)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('results/figures/01_skymap_hese.png', dpi=300)
    plt.close()
    print("-> Plot '01_skymap_hese.png' saved successfully.")

def plot_healpy_skymap_hese(df):
    """
    Plots HESE events on a Mollweide projection using healpy.
    This is the standard astrophysical representation for all-sky maps.
    """
    plt.figure(figsize=(10, 6))
    
    # 1. Conversione delle coordinate in radianti per healpy
    # Dec in colatitudine (theta): pi/2 - dec_rad
    theta = np.pi/2 - np.radians(df['Dec[deg]'])
    # RA in longitudine (phi): ra_rad
    phi = np.radians(df['RA[deg]'])
    
    # Ordiniamo per energia
    df_sorted = df.sort_values(by='log10(E/GeV)')
    
    # 2. Creiamo una mappa di base "vuota" (UNSEEN) solo per avere lo sfondo e il reticolo
    # NSIDE=16 è una risoluzione bassa, sufficiente per fare da tela di sfondo
    nside = 16 
    empty_map = np.full(hp.nside2npix(nside), hp.UNSEEN)
    
    # Inizializziamo la proiezione Mollweide
    # rot=(180, 0, 0) centra la mappa a RA = 180°
    hp.mollview(empty_map, 
                title='HESE Events (HEALPix Mollweide Projection)', 
                cbar=False, 
                coord=['C'],     # C = Coordinate Equatoriali
                rot=(180, 0, 0), 
                notext=True,
                margins=(0.02, 0.02, 0.02, 0.02))
    
    # Aggiungiamo il reticolo (meridiani e paralleli)
    hp.graticule(dpar=30, dmer=30, color='gray', alpha=0.5)
    
    # 3. Sovrapponiamo i singoli eventi come scatter plot sulla proiezione
    sc = hp.projscatter(theta, 
                        phi, 
                        c=df_sorted['log10(E/GeV)'], 
                        cmap='turbo', 
                        s=30,           # Dimensione punti
                        alpha=0.9, 
                        edgecolors='black', 
                        linewidths=0.5)
    
    # 4. Aggiungiamo la Colorbar di matplotlib personalizzata
    # Usiamo l'asse corrente (gca) generato da healpy
    ax = plt.gca()
    cbar = plt.colorbar(sc, ax=ax, orientation='horizontal', shrink=0.6, pad=0.05)
    cbar.set_label(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    plt.savefig('results/figures/01_healpy_skymap_hese.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("-> Plot '01_healpy_skymap_hese.png' saved successfully.")

def plot_declination_distribution(df):
    """
    Plots the distribution of sin(Declination) to show how Earth filters particles,
    resulting in different counting rates between the Northern and Southern hemispheres.
    """
    plt.figure(figsize=(8, 5))
    
    # Calculate sin(Dec) - converting degrees to radians first
    sin_dec = np.sin(np.radians(df['Dec[deg]']))
    
    plt.hist(sin_dec, bins=50, color='coral', edgecolor='black', alpha=0.7)
    plt.title(r'Distribution of $\sin(\mathrm{Declination})$', fontsize=14)
    plt.xlabel(r'$\sin(\mathrm{Dec})$', fontsize=12)
    plt.ylabel('Counts', fontsize=12)
    
    # Add a vertical line at 0 to explicitly separate North and South
    plt.axvline(0, color='red', linestyle='--', label='Equator (Earth filtering)')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('results/figures/01_declination_distribution.png', dpi=300)
    plt.close()
    print("-> Plot '01_declination_distribution.png' saved successfully.")

def plot_energy_vs_declination(df):
    """
    Plots a 2D histogram of Energy vs Declination to visually show 
    how the background depends on both viewing angle and energy.
    """
    plt.figure(figsize=(9, 6))
    
    # 2D Histogram
    h = plt.hist2d(np.sin(np.radians(df['Dec[deg]'])), df['log10(E/GeV)'], 
                   bins=[50, 50], cmap='viridis', cmin=1)
    
    plt.colorbar(h[3], label='Counts')
    plt.title('Energy vs Declination (2D Histogram)', fontsize=14)
    plt.xlabel(r'$\sin(\mathrm{Dec})$', fontsize=12)
    plt.ylabel(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    
    # Equator line for reference
    plt.axvline(0, color='red', linestyle='--', alpha=0.8, label='Equator')
    plt.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('results/figures/01_energy_vs_declination.png', dpi=300)
    plt.close()
    print("-> Plot '01_energy_vs_declination.png' saved successfully.")

def load_hese_data(filepath):
    """
    Loads HESE data and standardizes its format to be compatible with the Tracks dataset.
    Converts RA and Dec from radians to degrees, and Energy to log10(E/GeV).
    """
    print(f"Loading HESE data from: {filepath}")
    
    # Il file HESE è un normale CSV delimitato da virgole
    df_hese = pd.read_csv(filepath)
    
    # 1. Convertiamo ra e dec da radianti a gradi
    df_hese['RA[deg]'] = np.degrees(df_hese['ra'])
    df_hese['Dec[deg]'] = np.degrees(df_hese['dec'])
    
    # 2. Convertiamo l'energia in scala logaritmica (log10(E/GeV))
    df_hese['log10(E/GeV)'] = np.log10(df_hese['energy'])
    
    print(f"-> Successfully loaded {len(df_hese)} HESE events.")
    print("-> Standardized units (rad -> deg, GeV -> log10) to match Tracks.")
    
    return df_hese

def compare_tracks_vs_hese(df_tracks, df_hese):
    """
    Overlays the energy histograms of the Tracks sample and the HESE sample.
    Now takes both DataFrames directly as arguments.
    """
    plt.figure(figsize=(9, 6))
    
    # Plot Tracks
    plt.hist(df_tracks['log10(E/GeV)'], bins=50, color='steelblue', alpha=0.6, 
             label=f'Tracks (n={len(df_tracks)})', edgecolor='black')
             
    # Plot HESE (ora la colonna 'log10(E/GeV)' esiste grazie alla nuova funzione!)
    plt.hist(df_hese['log10(E/GeV)'], bins=20, color='darkorange', alpha=0.9, 
             label=f'HESE (n={len(df_hese)})', edgecolor='black')

    plt.title('Energy Distribution Comparison: Tracks vs HESE', fontsize=14)
    plt.xlabel(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    plt.ylabel('Counts', fontsize=12)
    
    # La scala logaritmica sull'asse Y è obbligatoria per via della differenza di scala
    plt.yscale('log') 
    
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('results/figures/01_tracks_vs_hese.png', dpi=300)
    plt.close()
    print("-> Plot '01_tracks_vs_hese.png' saved successfully.")


def main():
    # Ensure the results directory exists
    os.makedirs('results/figures', exist_ok=True)
    
    # Define file paths
    tracks_folder = "data/raw/dataverse_tracks/events/"
    hese_file = "data/raw/dataverse_hese/data.csv" 
    
    # 1. Load Data
    print("\n--- Step 1: Ingestion & Data Exploration ---")
    df_tracks = load_icecube_data(tracks_folder)
    df_hese = load_hese_data(hese_file)
    
    # Basic Safety Check
    if df_tracks.empty:
        print("Execution stopped: No track data loaded.")
        return

    # 2. Generating Plots
    print("\n--- Generating Plots ---")
    
    # --- Standard matplotlib plots (Tracks) ---
    plot_energy_distribution(df_tracks)
    plot_declination_distribution(df_tracks)
    plot_energy_vs_declination(df_tracks)
    plot_skymap_tracks(df_tracks)
    # --- Standard matplotlib plots (hese) ---
    plot_skymap_hese(df_hese)
    # --- Comparative plots ---
    if not df_hese.empty:
        compare_tracks_vs_hese(df_tracks, df_hese)
        
    # --- Advanced HEALPix Skymaps ---
    print("\n--- Generating HEALPix Skymaps ---")
    plot_healpy_skymap_tracks(df_tracks)
    
    if not df_hese.empty:
        plot_healpy_skymap_hese(df_hese)
    
    print("\nData exploration complete. All plots saved in 'results/figures/'.")

if __name__ == "__main__":
    main()