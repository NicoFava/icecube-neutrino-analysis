import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import glob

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

def plot_skymap(df):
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

def compare_tracks_vs_hese(df_tracks, hese_filepath):
    """
    Overlays the energy histograms of the Tracks sample and the HESE sample.
    Highlights that Tracks are dominated by low-energy background, 
    while HESE starts at much higher energies.
    """
    if not os.path.exists(hese_filepath):
        print(f"HESE file not found at {hese_filepath}. Skipping comparison plot.")
        return

    # Load HESE data
    print(f"Loading HESE data from: {hese_filepath}")
    with open(hese_filepath, 'r') as f:
        first_line = f.readline()
        header = first_line.replace('#', '').split()
    df_hese = pd.read_csv(hese_filepath, sep=r'\s+', names=header, skiprows=1)

    plt.figure(figsize=(9, 6))
    
    # Plot Tracks
    plt.hist(df_tracks['log10(E/GeV)'], bins=50, color='steelblue', alpha=0.6, 
             label=f'Tracks (n={len(df_tracks)})', edgecolor='black')
    
    # Safely extract HESE energy (assuming the column is named the same, adjust if needed)
    if 'log10(E/GeV)' in df_hese.columns:
        hese_energy = df_hese['log10(E/GeV)']
    else:
        # Fallback if HESE file has a different column name for energy
        print("Warning: 'log10(E/GeV)' not found in HESE. Trying to use the first column.")
        hese_energy = df_hese.iloc[:, 0]
        
    # Plot HESE
    plt.hist(hese_energy, bins=20, color='darkorange', alpha=0.8, 
             label=f'HESE (n={len(df_hese)})', edgecolor='black')

    plt.title('Energy Distribution Comparison: Tracks vs HESE', fontsize=14)
    plt.xlabel(r'$\log_{10}(E/\mathrm{GeV})$', fontsize=12)
    plt.ylabel('Counts', fontsize=12)
    
    # Log scale is mandatory here to see both the millions of Tracks and the ~170 HESE events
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
    
    # Folder containing multiple CSV files for the Tracks seasons
    tracks_folder = "data/raw/dataverse_files/events/"
    # Path to the single HESE CSV file
    # hese_file = "data/raw/dataverse_files/hese/HESE.csv" 
    
    if not os.path.exists(tracks_folder):
        print(f"Directory not found: {tracks_folder}. Please check your paths.")
        return

    # 1. Load Data (Iterate over all files in the folder)
    print("\n--- Step 1: Ingestion & Data Exploration ---")
    df_tracks = load_icecube_data(tracks_folder)
    
    if df_tracks.empty:
        print("Execution stopped: No track data loaded.")
        return

    # 2. Basic Information
    print("\nDataset Info:")
    print(df_tracks.info())
    print("\nBasic Descriptive Statistics:")
    print(df_tracks[['log10(E/GeV)', 'AngErr[deg]', 'RA[deg]', 'Dec[deg]']].describe())
    
    # 3. Plotting
    print("\n--- Generating Plots ---")
    plot_energy_distribution(df_tracks)
    plot_skymap(df_tracks)
    plot_declination_distribution(df_tracks)
    plot_energy_vs_declination(df_tracks)
    # compare_tracks_vs_hese(df_tracks, hese_file)
    
    print("\nData exploration complete. All plots saved in 'results/figures/'.")

if __name__ == "__main__":
    main()