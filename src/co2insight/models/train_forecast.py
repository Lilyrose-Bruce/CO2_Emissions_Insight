from prophet import Prophet
from prophet.serialize import model_to_json
from prophet.diagnostics import cross_validation, performance_metrics
import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)

def train_test_split_prophet(df):
    test_years = 5
    all_train =[]
    all_test = []
    splits = {}

    df['year'] = df['year'].astype(int)

    for country,df_country in df.groupby('country'):
        df_country = df_country.sort_values('year')

        df_prophet = pd.DataFrame({
            'ds': pd.to_datetime(df_country['year'],format='%Y'),
            'y': df_country['total_co2_emission_including_lucf_mt'],
            'country':country
        })
        
        if len(df_prophet) > test_years:
            train = df_prophet.iloc[:-test_years]
            test = df_prophet.iloc[-test_years:]
        else:
            # If few records, use all for training
            train = df_prophet
            test = pd.DataFrame(columns=df_prophet.columns)

        all_train.append(train)
        all_test.append(test)
        splits[country] = {'train': train, 'test': test}

    # Combine into global DataFrames
    train_df = pd.concat(all_train, ignore_index=True)
    test_df = pd.concat(all_test, ignore_index=True)

    return train_df, test_df, splits


def train_prophet(df,model_dir):
    #train the model per country
    trained_models = {}
    _,_,splits = train_test_split_prophet(df)

    for country,split in splits.items():
        df_train = split['train']

        # Skip countries with too few records
        if len(df_train) < 5:
            logger.warning(f"Not enough data to train {country}, skipping.")
            continue

        try:
            model = Prophet(yearly_seasonality=False, seasonality_mode='additive',changepoint_prior_scale=0.1)
            model.fit(df_train)

            model_path = os.path.join(model_dir, f"{country}_prophet.json")
            
            with open(model_path,"w") as fout:
                fout.write(model_to_json(model))
            
            trained_models[country] = model_path
            logger.info(f"Trained and saved Prophet model for {country}")

        except Exception as e:
            logger.warning(f"Error training model for {country}: {e}")

    return trained_models