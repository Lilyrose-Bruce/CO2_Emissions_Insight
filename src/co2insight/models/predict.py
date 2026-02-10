import pandas as pd
import os
import json
from prophet.serialize import model_from_json 
import logging

logger = logging.getLogger(__name__)

def generate_predictions(df,model_dir,forecast_dir,forecast_horizon):
    countries = df['country'].unique()
    forecast_list = []

    for country in countries:
        model_path = os.path.join(model_dir,f"{country}_prophet.json")
        if not os.path.exists(model_path):
            logger.warning(f"Model for {country} not found. Skipping")
            continue

        try:
            with open(model_path,"r") as fin:
                model_json = fin.read()
                model = model_from_json(model_json)  
            
            country_data = df[df['country'] == country].sort_values('year')
            last_year = int(country_data['year'].max())

            future = model.make_future_dataframe(periods = forecast_horizon,freq = 'YS')
            forecast = model.predict(future)

            forecast_future = forecast.tail(forecast_horizon)
            
            forecast_df = pd.DataFrame({
                'country': country,
                'year': [last_year+ i for i in range(1,forecast_horizon+1)],
                'predicted_co2_emission_including_lucf(mt)' : forecast_future["yhat"].values,
                'lower_ci' : forecast_future["yhat_lower"].values,
                'upper_ci': forecast_future["yhat_upper"].values
              }) 
            
            forecast_list.append(forecast_df)
            logger.info(f"Forecasted {forecast_horizon} years for {country}")

        except Exception as e:
            logger.error(f"Error generating forecast for {country}: {e}")

    forecast_all = pd.concat(forecast_list,ignore_index = True)
    forecast_path = os.path.join(forecast_dir, "co2_emissions_forecast2.csv")
    forecast_all.to_csv(forecast_path, index=False)
    return forecast_all
