# UK Crime Intelligence Analysis

## What is this project?

This project analyzes UK street crime data to identify patterns, trends, and insights that can help law enforcement and policymakers make data-driven decisions. It processes crime data from police forces across England and Wales to generate actionable intelligence.

## Key Features

- **Crime Pattern Analysis**: Identifies crime trends across regions and time periods
- **Geospatial Mapping**: Visualizes crime hotspots using interactive maps
- **Risk Assessment**: Classifies areas by crime risk levels
- **Forecasting**: Predicts future crime trends using statistical models
- **Data Visualization**: Generates charts and maps for decision making

## Notebooks

Detailed analysis is available in the following Jupyter notebooks:

- [01_data_cleaning.ipynb](notebooks/01_data_cleaning.ipynb) - Data cleaning and preprocessing
- [02_eda_analysis.ipynb](notebooks/02_eda_analysis.ipynb) - Exploratory data analysis
- [03_geospatial_analysis.ipynb](notebooks/03_geospatial_analysis.ipynb) - Geospatial analysis and mapping
- [04_modeling_forecasting.ipynb](notebooks/04_modeling_forecasting.ipynb) - Crime forecasting models
- [roughbook.ipynb](notebooks/roughbook.ipynb) - Complete analysis notebook

## Reports
- [Report PDF](reports/Executive_Brief_UK_Crime_Data.pdf) - PDF Version
- [Report Markdown](reports/Insights&Recommendations.md) - Markdown Version

## How it works

The system processes monthly street crime reports from UK police forces, covering data from 2023-2026. It performs:

1. Data cleaning and standardization
2. Crime pattern analysis by type, location, and time
3. Risk classification of areas (high/low risk)
4. Geospatial clustering of crime hotspots
5. Crime volume forecasting using machine learning models

## Why it matters

Understanding crime patterns helps:
- **Law enforcement** allocate resources effectively
- **Policymakers** develop targeted crime prevention strategies
- **Researchers** identify long-term trends
- **Communities** prepare for seasonal crime variations

## Data Sources

The project uses official UK police street crime data from:
- 43 police forces across England and Wales
- Monthly reports from 2023-2026
- Over 17 million crime incidents

## Outputs

- Interactive crime maps and visualizations
- Crime trend reports
- Risk assessment dashboards
- Crime volume forecasts
- Policy recommendations

## Usage

Place dataset in the `/data` folder  
[Dataset Download](https://policeuk-data.s3.amazonaws.com/download/cfa63cbc652ae57240baa409d0d12249c366f16c.zip)

Run the analysis with:
`bash
python src/main.py
`


## Results

The analysis produces:
- Crime pattern insights
- Geospatial heat maps
- Risk classification reports
- Crime volume forecasts
- Policy recommendations