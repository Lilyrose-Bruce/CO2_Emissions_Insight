import pandas as pd
import logging
import re

logger = logging.getLogger(__name__)

def clean_missing_values(df):
    df_clean = df.copy()

    #1. Interpolate sectoral emissions per country (time series continuity)
    sector_cols = ['Transportation (Mt)', 'Other Fuel Combustion (Mt)', 'Manufacturing/Construction (Mt)','Industrial Processes (Mt)', 'Electricity/Heat (Mt)', 'Bunker Fuels (Mt)', 'Building (Mt)']

    for col in sector_cols:
        df_clean[col] = (
            df_clean.groupby('Country')[col].transform(lambda x: x.interpolate(method='linear', limit_direction='both'))
        )

    #Regional median fallback for fully missing countries
    for col in sector_cols:
        df_clean[col] = (
            df_clean.groupby('Sub-Region')[col].transform(lambda x: x.fillna(x.median())))

  
    #2. Handle GDP columns
    gdp_cols = ['GDP PER CAPITA (USD)', 'GDP PER CAPITA PPP (USD)']

    #(a) Linear interpolation per country (for partial gaps)
    for col in gdp_cols:
        df_clean[col] = (
            df_clean.groupby('Country')[col].transform(lambda x: x.interpolate(method='linear', limit_direction='both'))
        )

    #(b) Regional median fallback for fully missing countries
    for col in gdp_cols:
        df_clean[col] = (
            df_clean.groupby('Sub-Region')[col].transform(lambda x: x.fillna(x.median()))
        )

    #3. Fugitive emissions = set to zero + flag
    df_clean['Fugitive Emissions (Mt)'] = df_clean['Fugitive Emissions (Mt)'].fillna(0)
    df_clean['Fugitive_Imputed'] = df_clean['Fugitive Emissions (Mt)'].isna().astype(int)

    #4. Verify no missing values remain
    null_summary = {
        "columns_with_nans": df_clean.isna().sum().loc[lambda x: x > 0].sort_values(ascending=False),
        "rows_by_country": df_clean[df_clean.isna().any(axis=1)].groupby('Country').size()
    }

    if null_summary["columns_with_nans"].any():
        logger.warning("Data still contains NaNs: %s", null_summary)
        print(null_summary["columns_with_nans"])
        print(null_summary["rows_by_country"])
    
    assert not null_summary["columns_with_nans"].any(), "Still contains NaNs after imputation!"
    return df_clean

def normalize_column_names(df):
    df.columns = [
    re.sub(r'_+', '_', re.sub(r'[^a-zA-Z0-9_]', '_', c.strip().lower().replace(' ', '_'))).strip('_')
    for c in df.columns
]

    return df

def one_step_clean(df):
    df = clean_missing_values(df)
    df = normalize_column_names(df)
    logger.info("Successfully cleaned data.")
    save_path = "C:/CO2 emissions insight/data/cleaned/cleaned_co2_emissions_data.csv"
    df.to_csv(save_path, index=False)
    return df