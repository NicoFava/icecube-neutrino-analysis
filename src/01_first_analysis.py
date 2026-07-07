import os
import pandas as pd
import matplotlib.pyplot as plt
import healpy as hp
import scipy.stats as stats
from numba import njit, prange
from astropy.coordinates import SkyCoord
import astropy.units as u

def load_data(filepath)
    """"Load the data from a CSV file"""
    df = pd.read_csv(filepath, sep=',', engine='python')
    df.columns = [c.strip().replace("#", "") for c in df.columns]
    return df
