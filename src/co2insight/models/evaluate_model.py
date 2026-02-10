import os
import pandas as pd
import logging
from prophet.serialize import model_from_json
from sklearn.metrics import mean_absolute_error, mean_squared_error
from co2insight.models.train_forecast import train_test_split_prophet

logger = logging.getLogger(__name__)

def evaluate_prophet(df,model_dir,output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    _,_,splits = train_test_split_prophet(df)

    results = []

    for country,split in splits.items():
        test_df =split['test']
        train_df = split['train']

        # Skip if no test data
        if test_df.empty:
            logger.warning(f"No test data for {country}, skipping.")
            continue

        model_path = os.path.join(model_dir,f"{country}_prophet.json")
        if not os.path.exists(model_path):
            logger.warning(f"No model found for {country}. Skipping evaluation.")
            continue

        try: 
            with open(model_path,"r") as fin:
                model_json = fin.read()
                model = model_from_json(model_json) 

            future = model.make_future_dataframe(periods=len(test_df),freq = 'YS')
            forecast = model.predict(future)
            
            forecast_test = forecast.tail(len(test_df))

            y_true = test_df["y"].values
            y_pred = forecast_test["yhat"].values

            #Metrics
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = mse**0.5
            mape = (abs((y_true - y_pred) / y_true)).mean() * 100

            results.append({
                "country": country,
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "mape": round(mape, 2),
                "mse": round(mse,2),
                "train_end": train_df['ds'].max().year,
                "test_start": test_df['ds'].min().year,
                "test_end": test_df['ds'].max().year
                })    

            logger.info(f"{country}: MAE={mae:.3f}, RMSE={rmse:.3f}, MAPE={mape:.2f}%")
       
        except Exception as e:
            logger.error(f"Error evaluating {country}: {e}")

    results_df = pd.DataFrame(results)
    results_csv = os.path.join(output_dir, "forecast_evaluation.csv")
    results_df.to_csv(results_csv, index=False)
    logger.info(f"Saved evaluation metrics to {results_csv}")

    return results_df