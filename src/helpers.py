import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import folium
from folium.plugins import HeatMap
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def check_column_match(filenames):
    """Check if all CSV files have matching columns"""
    df = [pd.read_csv(f) for f in filenames]

    master = None
    flag = 0
    for i in range(0, len(df)):
        if i == 0:
            master = df[i].columns
            continue
        if not (master == df[i].columns).all():
            print(f'df{i} : BAD!')
            flag = 1
    if flag == 1:
        print('[#] COLUMN MISMATCH DETECTED!')
        return False
    else:
        print("[#] ALL COLUMNS MATCH!")
        return True


def load_data(raw_data_files):
    """Load and concatenate data from multiple CSV files"""
    if check_column_match(raw_data_files):
        df = pd.concat(
            [pd.read_csv(f) for f in tqdm(raw_data_files, desc="Loading CSV files")],
            ignore_index=True
        )
        print("[#] DataFrame Loaded Successfully!")
        return df
    return None


def clean_data(df):
    """Basic data cleaning"""
    df.columns = df.columns.str.lower().str.replace(' ', '_')  # Make all the column names lower case and replace " " with "_"
    df['region'] = df['lsoa_name'].str[:-5]  # Standardize region names
    df = df.dropna(subset=["latitude", "longitude"])  # Drop rows with missing coordinates
    df["month"] = pd.to_datetime(df["month"])  # Convert month column to datetime

    df['dates'] = df['month']
    df["year"] = df["month"].dt.year
    df["month"] = df["month"].dt.month
    
    return df


def save_plot(plt, filename, visuals_dir="C:\\Users\\Alan\\Desktop\\A new beginning\\Projects\\UK_crime_intelligence\\visuals"):
    """Save plot to visuals directory"""
    import os
    if not os.path.exists(visuals_dir):
        os.makedirs(visuals_dir)
    plt.savefig(f"{visuals_dir}\\{filename}", bbox_inches='tight')
    # plt.show()
    
    
def create_map(df, year_selection, visuals_dir="C:\\Users\\Alan\\Desktop\\A new beginning\\Projects\\UK_crime_intelligence\\visuals"):
    """Create and save crime map"""
    import os
    print('Generating Map for {}...'.format(year_selection))
    mdf = df[df['year'].isin([year_selection])]  # Filter because data is too much for map

    map_center = [mdf["latitude"].mean(), mdf["longitude"].mean()]

    crime_map = folium.Map(location=map_center, zoom_start=6)

    heat_data = mdf[["latitude", "longitude"]].values.tolist()

    HeatMap(heat_data).add_to(crime_map)

    map_save_location = f"{visuals_dir}\\crime_map.html"
    crime_map.save(map_save_location)
    print(f"Map saved! @ '{map_save_location}'")