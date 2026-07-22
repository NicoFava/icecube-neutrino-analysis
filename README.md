<div align="center">
  <a href="#english-version-gb">🇬🇧 English</a> &nbsp;&bull;&nbsp; <a href="#versione-italiana-it">🇮🇹 Italiano</a>
</div>

---

# <a id="english-version-gb"></a> 🇬🇧 IceCube Neutrino Point-Source Analysis

<p align="center">
  <img src="results/final_presentation/01_skymap_zoom.png" width="48%" alt="Skymap Zoom" />
  <img src="results/final_presentation/03_likelihood_scan.png" width="48%" alt="Likelihood Scan" />
</p>

*Left: Skymap of neutrino events. Right: Unbinned likelihood scan for spatial clustering.*

## Overview
This repository contains the analysis suite developed for the **Computational Laboratory of Particles, Astroparticles, and Fundamental Interactions** (Master's Degree in Physics, Università degli Studi di Milano).
The project focuses on searching for astrophysical neutrino point sources (e.g., NGC 1068, TXS 0506+056) using the IceCube 14-year Track Data Release and High-Energy Starting Events (HESE).

## Key Features
- **Data Exploration & Visualization:** HEALPix skymaps for event distributions and energy-declination dependencies.
- **Background Estimation:** Monte Carlo Right Ascension scrambling to evaluate detector exposure and background rates.
- **Statistical Analysis:** Unbinned maximum likelihood method to identify source association and spatial clustering.
- **Significance Testing:** Extraction of Test Statistic (TS) distributions and p-value calculation accounting for the look-elsewhere effect.

## Project Structure
- `src/01_data_exploration.py`: Dataset loading, filtering, and initial visual representations.
- `src/02_target_selection.py`: Definition of astrophysical targets and coordinate handling.
- `src/03_background_scrambling.py` & `04_background_scrambling_weight.py`: Background simulations via RA scrambling.
- `src/05_unbinned_likelihood.py` & `06_unbinned_total_likelihood.py`: Likelihood ratio maximization routines.
- `src/07_final_pipeline.py`: Complete end-to-end execution pipeline.
- `results/`: Directory containing generated plots, TS distributions, and final presentation figures.

## Author
**Nicolò Favagrossa** *Master's Student in Physics (Elementary Particles and Astroparticles) @ Università degli Studi di Milano*

---
<br><br>

# <a id="versione-italiana-it"></a> 🇮🇹 Analisi di Sorgenti Puntiformi di Neutrini con IceCube

<p align="center">
  <img src="results/final_presentation/01_skymap_zoom.png" width="48%" alt="Skymap Zoom" />
  <img src="results/final_presentation/03_likelihood_scan.png" width="48%" alt="Likelihood Scan" />
</p>

*A sinistra: Mappa del cielo degli eventi. A destra: Scan della likelihood unbinned per il clustering spaziale.*

## Descrizione
Questa repository contiene la suite di analisi sviluppata per il corso di **Laboratorio Computazionale di Particelle, Astroparticelle e Interazioni Fondamentali** (Laurea Magistrale in Fisica, Università degli Studi di Milano).
Il progetto è incentrato sulla ricerca di sorgenti astrofisiche puntiformi di neutrini (es. NGC 1068, TXS 0506+056) utilizzando i dati pubblici di IceCube (14-year Track Data) e gli eventi HESE.

## Caratteristiche Principali
- **Esplorazione e Visualizzazione:** Creazione di mappe HEALPix per la distribuzione degli eventi e l'analisi dell'energia al variare della declinazione.
- **Stima del Fondo:** Metodi Monte Carlo con scrambling dell'Ascensione Retta per la valutazione dell'esposizione del rivelatore e dei conteggi di fondo.
- **Analisi Statistica:** Metodo della massima verosimiglianza (likelihood unbinned) per identificare associazioni direzionali con le sorgenti.
- **Calcolo della Significatività:** Estrazione delle distribuzioni della Test Statistic (TS) e calcolo dei p-value per stimare la validità statistica.

## Struttura del Progetto
- `src/01_data_exploration.py`: Caricamento dataset, filtraggio ed esplorazione visiva preliminare.
- `src/02_target_selection.py`: Selezione dei target astrofisici e formattazione delle coordinate.
- `src/03_background_scrambling.py` & `04_background_scrambling_weight.py`: Simulazioni del fondo tramite scrambling.
- `src/05_unbinned_likelihood.py` & `06_unbinned_total_likelihood.py`: Implementazione e massimizzazione del rapporto di likelihood.
- `src/07_final_pipeline.py`: Esecuzione automatizzata dell'intera pipeline di analisi.
- `results/`: Cartella con i grafici generati, i dati intermedi e le figure della presentazione finale.

## Autore
**Nicolò Favagrossa** *Studente di Laurea Magistrale in Fisica (Particelle Elementari e Astroparticelle) @ Università degli Studi di Milano*
