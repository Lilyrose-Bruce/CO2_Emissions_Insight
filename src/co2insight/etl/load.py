from co2insight.db.db_utils import get_engine 
import logging

logger = logging.getLogger(__name__)

def load_to_postgres(df,table_name="co2_emissions"):
    try:
        engine = get_engine()
        with engine.begin() as conn:
            df.to_sql(table_name,conn,if_exists="replace",index=False)
        logger.info(f"Loaded {len(df)} records into '{table_name}' successfully.")
    except Exception as e:
        logger.error(f"Error loading data into Postgress: {e}")
        raise

    return True

