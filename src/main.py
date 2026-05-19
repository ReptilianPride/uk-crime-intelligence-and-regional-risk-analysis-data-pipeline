import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import sys

# Add the src directory to the path so we can import helpers
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import helper functions
from helpers import *

def main():
    # Load data files
    print('Locating dataset...')
    raw_data_files = glob.glob('../data/**/*-street.csv', recursive=True)
    
    # Load and clean data
    df = load_data(raw_data_files)
    df = clean_data(df)
    
    # Crime Type Analysis
    crime_counts = df["crime_type"].value_counts()
    plt.figure(figsize=(10,5))
    sns.barplot(x=crime_counts.values, y=crime_counts.index)
    sns.despine()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.title("Crime Types in Frequency")
    save_plot(plt, "crime_types.png")
    plt.close()
    
    # Monthly crime counts
    monthly_crime = df.groupby('dates').size().sort_index()
    rolling_3m = monthly_crime.rolling(window=5).mean()
    
    # Plot original trend and rolling average
    plt.figure(figsize=(12, 5))
    sns.lineplot(x=monthly_crime.index, y=monthly_crime.values, label='Monthly Crime Count')
    sns.lineplot(x=rolling_3m.index, y=rolling_3m.values, label='5-Month Rolling Average')
    sns.despine()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.title("Crime Trend Timeline with 5-Month Rolling Average")
    plt.xlabel("Month")
    plt.ylabel("Number of Crimes")
    plt.legend()
    save_plot(plt, "crime_trend.png")
    plt.close()
    
    # Crime Area of Interest Analysis
    region_crime = df.groupby(['region', 'location']).size().reset_index(name='count')
    region_crime['rate'] = region_crime['count'] / region_crime['count'].sum()
    top10 = region_crime.nlargest(10, 'rate')
    
    # Pivot for stacked bar
    pivoted = top10.pivot(index='location', columns='region', values='rate').fillna(0)
    
    pivoted.plot(kind='barh', stacked=True, figsize=(10, 5))
    sns.despine()
    plt.title("Top Crime Area of Interest Volume Rate")
    plt.xlabel("")
    plt.ylabel("Rate")
    plt.legend(title='Region', bbox_to_anchor=(1.05, 1), loc='upper left')
    save_plot(plt, "crime_areas.png")
    plt.close()
    
    # Prime Crime Report Analysis
    region_crime_by_year = df.groupby(['falls_within','year']).size().reset_index(name='count')
    plt.figure(figsize=(10,2))
    sns.barplot(data=region_crime_by_year.nlargest(10,'count'),x='count',y='falls_within',hue='year',palette='tab10')
    sns.despine()
    plt.title("Prime Crime Report Volume")
    save_plot(plt, "prime_crime_report.png")
    plt.close()
    
    # Regional Crime Analysis
    (df.groupby(['region', 'year']).size()
       .unstack()
       .assign(total=lambda x: x.sum(axis=1))
       .nlargest(10, 'total')
       .drop(columns='total')
       .sort_values(by=df['year'].max(), ascending=True)
       .plot(kind='barh', stacked=True, figsize=(10, 6), colormap='tab10'))
    
    sns.despine()
    plt.title("Top 10 Regions by Crime Rate")
    plt.xlabel("Count")
    plt.ylabel("")
    plt.legend(title='Year', bbox_to_anchor=(1.05, 1), loc='upper left')
    save_plot(plt, "regional_crime.png")
    plt.close()
    
    # Geospatial Mapping
    create_map(df, 2025)
    
    # Crime Severity Proxy
    high_risk = ["violence", "robbery", "weapon", "assault"]
    
    df["risk_level"] = df["crime_type"].apply(
        lambda x: "High" if any(k in x.lower() for k in high_risk) else "Low"
    )
    
    # Visualize this
    df['risk_level'].value_counts().plot(kind='pie', autopct='%1.1f%%',
                                          wedgeprops={'width': 0.5})
    plt.title("Crime Risk Level Distribution")
    plt.ylabel("")
    save_plot(plt, "crime_risk_level.png")
    plt.close()
    
    # Risk Distribution by Region
    risk_by_region = df.groupby(["region", "risk_level"]).size().unstack()
    
    top20_high_risk=(risk_by_region
                     .nlargest(20,'High')
                     .sort_values('High', ascending=True))
    
    top20_high_risk.plot(
        kind='barh', stacked=True, figsize=(10, 6),
        color={'High': "#BC0000", 'Low': "#00000079"}
    )
    sns.despine()
    plt.title("Risk Distribution by Region (Top 20)")
    plt.xlabel("Count")
    plt.ylabel("")
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.legend(title='Risk Level', bbox_to_anchor=(1.05, 1), loc='center')
    save_plot(plt, "risk_distribution.png")
    plt.close()
    
    # Final Table Summary
    summary = pd.DataFrame({
        "Metric": ["Total Crimes", "Regions Covered", "Top Crime Type"],
        "Value": [
            len(df),
            df["region"].nunique(),
            df["crime_type"].value_counts().index[0]
        ]
    })
    
    print(summary)
    
    # Advanced Analysis
    # Find k means risk co-ordinate cluster centers
    # Sample coordinates for performance
    coords = df[["latitude", "longitude"]].dropna().sample(
        min(10000, len(df)),
        random_state=42
    )
    
    # Fit clustering model
    kmeans = KMeans(n_clusters=20, random_state=42, n_init=20)
    coords["cluster"] = kmeans.fit_predict(coords)
    
    # Cluster centers
    cluster_centers = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=["latitude", "longitude"]
    )
    
    # View Clusters
    cluster_map = folium.Map(
        location=[df["latitude"].mean(), df["longitude"].mean()],
        zoom_start=6
    )
    
    for _, row in cluster_centers.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=8,
            fill=True,
            color='red',
            fill_color='red'
        ).add_to(cluster_map)
    
    cluster_map.save("../visuals/cluster_map.html")
    print("Cluster map saved! @ '../visuals/cluster_map.html'")
    
    # Composite Regional Risk Score by year
    region_summary = df.groupby(["region", "year"]).agg(
        total_crimes=("crime_type", "count"),
        high_risk_crimes=("risk_level", lambda x: (x == "High").sum())
    )
    
    region_summary["high_risk_ratio"] = (
        region_summary["high_risk_crimes"] /
        region_summary["total_crimes"]
    )
    
    # Normalize components
    region_summary["volume_norm"] = (
        region_summary.groupby("year")["total_crimes"]
        .transform(lambda x: x / x.max())
    )
    
    region_summary["risk_ratio_norm"] = (
        region_summary.groupby("year")["high_risk_ratio"]
        .transform(lambda x: x / x.max())
    )
    
    # Weighted score
    region_summary["risk_score"] = (
        0.6 * region_summary["volume_norm"] +
        0.4 * region_summary["risk_ratio_norm"]
    )
    
    region_summary = region_summary.sort_values(
        ["year", "risk_score"],
        ascending=[True, False]
    )
    
    region_summary.reset_index(inplace=True)
    
    # View the above output
    filtered_region_summary=region_summary[region_summary['risk_score']>0.4][['region','year','risk_score']].pivot_table(
        index="region",
        columns="year",
        values="risk_score"
    )
    
    plt.figure(figsize=(5, 8))
    sns.heatmap(
        filtered_region_summary,
        annot=True,        # show values in cells
        fmt='.2f',         # 2 decimal places
        cmap='RdYlGn_r',   # red = high risk, green = low
        linewidths=0.5,
        vmin=0,
    )
    plt.title("Region Risk Rate Overview (More Red = higher risk)")
    plt.tight_layout()
    save_plot(plt, "region_risk_heatmap.png")
    plt.close()
    
    # Crime trend forecasting for next 12 months
    dates_counts = (
        df.groupby("dates")
          .size()
          .reset_index(name="crime_count")
          .sort_values("dates")
    )
    dates_counts["time_index"] = np.arange(len(dates_counts))
    
    X = dates_counts[["time_index"]]
    y = dates_counts["crime_count"]
    
    model = LinearRegression()
    model.fit(X, y)
    
    # Forecast next 12 months — generate real dates
    last_date = dates_counts["dates"].max()
    future_dates = pd.date_range(start=last_date, periods=13, freq="MS")[1:]  # MS = Month Start
    
    future = pd.DataFrame({
        "dates": future_dates,
        "time_index": np.arange(len(dates_counts), len(dates_counts) + 12)
    })
    future["forecast"] = model.predict(future[["time_index"]])
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    
    sns.lineplot(
        data=dates_counts, x="dates", y="crime_count",
        ax=ax, color='steelblue', linewidth=2, label="Historical"
    )
    
    sns.lineplot(
        data=future, x="dates", y="forecast",
        ax=ax, color='tomato', linewidth=2, linestyle="--", label="Forecast"
    )
    
    # Shaded region and divider now use real dates too
    ax.axvspan(future_dates[0], future_dates[-1], alpha=0.05, color='tomato')
    ax.axvline(x=last_date, color='grey', linestyle=':', linewidth=1.5, label="Forecast Start")
    
    sns.despine()
    ax.set_title("Crime Volume Forecast", fontsize=14, fontweight='bold')
    ax.set_xlabel("Date")
    ax.set_ylabel("Crime Count")
    ax.legend()
    save_plot(plt, "crime_forecast.png")
    plt.close()
    
    # Holt-Winters Exponential Smoothing Forecast
    # Prepare monthly crime counts
    monthly_crime = (df.groupby('dates')
                       .size()
                       .sort_index()
                       .asfreq('MS'))
    
    # Fit Holt-Winters model
    hw_model = ExponentialSmoothing(
        monthly_crime,
        trend='add',
        seasonal='add',
        seasonal_periods=12
    ).fit()
    
    forecast = hw_model.forecast(12)
    
    # Plot historical data and forecast
    plt.figure(figsize=(12, 5))
    
    sns.lineplot(
        x=monthly_crime.index,
        y=monthly_crime.values,
        label='Historical Crime Count'
    )
    
    sns.lineplot(
        x=forecast.index,
        y=forecast.values,
        label='12-Month Forecast'
    )
    
    sns.despine()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.title("Crime Volume Forecast using Holt-Winters Exponential Smoothing")
    plt.xlabel("Month")
    plt.ylabel("Number of Crimes")
    plt.legend()
    save_plot(plt, "holt_winters_forecast.png")
    plt.close()

if __name__ == "__main__":
    main()
    print('[#] Program has ended!')