import pandas as pd
import logging

logger = logging.getLogger(__name__)

def load_raw_csv(path):
    df = pd.read_csv(path)
    logger.info(f"Extracted {len(df)} records successfully.")
    return df