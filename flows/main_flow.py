import os
from prefect.flows import flow
from prefect.tasks import task
import sys
import logging
from pathlib import Path
from co2insight.etl.extract import load_raw_csv
from co2insight.etl.transform import one_step_clean
from co2insight.etl.load import load_to_postgres
from co2insight.db.db_utils import init_db
from co2insight.models.train_rf_model import train_rf, train_test_split_rf
from co2insight.models.train_forecast import train_prophet
from co2insight.models.evaluate_model import evaluate_prophet
from co2insight.models.predict import generate_predictions
from co2insight.utils.explainability import compute_shap,summarize_country_importance

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

os.makedirs("logs", exist_ok=True)

logging.basicConfig(level=logging.INFO,format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.FileHandler("logs/pipeline.log"),logging.StreamHandler()]
)
logger = logging.getLogger("main_flow")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" /"co2 Emission Africa.csv"
RF_DIR = PROJECT_ROOT / "models" / "rf"
PROPHET_DIR = PROJECT_ROOT / "models" / "prophet"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"

#Prefect Tasks
@task
def setup_database():
    init_db()

@task
def extract_data(raw_path):
    return load_raw_csv(raw_path)

@task
def clean_data(df):
    return one_step_clean(df)

@task
def load_data(df):
    load_to_postgres(df)

@task
def train_driver_model(df,rf_dir):
    logger.info("Training random Forest Model")
    return train_rf(df,rf_dir)

@task
def train_prophet_models(df,prophet_dir):
    prophet_models = train_prophet(df,prophet_dir)
    return prophet_models

@task
def evaluate_prophet_models(df,prophet_dir,output_dir):
    return evaluate_prophet(df,prophet_dir,output_dir)

@task
def forecast(df,prophet_dir,forecast_horizon):
    forecast_dir = PROJECT_ROOT / "data" / "processed"
    return generate_predictions(df,prophet_dir,forecast_dir,forecast_horizon)
    
@task
def explain_with_shap(df,model):
    save_dir = PROJECT_ROOT / "data" / "explain"
    X_train,X_test,_,_ = train_test_split_rf(df)
    shap_values = compute_shap(model,X_train,X_test)
    shap_country = summarize_country_importance(shap_values,X_test,save_dir)
    return shap_country


@flow(name="co2_emission_pipeline")
def main_flow(rf_dir,prophet_dir,raw_path,output_dir):
    logger.info("Starting CO2 Insight Flow")
    setup_database()

    raw_df = extract_data(raw_path)
    clean_df = clean_data(raw_df)
    load_data(clean_df)

    prophet_models = train_prophet_models(clean_df,prophet_dir)
    results = evaluate_prophet_models(clean_df,prophet_dir,output_dir)
    forecast_df = forecast(clean_df,prophet_dir,forecast_horizon = 5)
    rf_model = train_driver_model(clean_df,rf_dir)
    shap_country = explain_with_shap(clean_df,rf_model)
    
    logger.info("Pipeline completed successfully")
    return forecast_df,results,shap_country
   
if __name__=="__main__":
    main_flow(RF_DIR,PROPHET_DIR,DATA_PATH,RESULTS_DIR)