import os
from sqlalchemy import create_engine
from sqlalchemy import text
from dotenv import load_dotenv
load_dotenv()

def get_engine():
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB")

    url = f"postgresql://{user}:{password}@{host}:{port}/{db}"
    return create_engine(url)

def init_db():
    engine = get_engine()

    with engine.begin() as conn:
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS co2_emissions (
            id SERIAL PRIMARY KEY,
            sub_region VARCHAR(100),
            code VARCHAR(10),
            year INT,
            population BIGINT,
            gdp_per_capita_usd FLOAT,
            gdp_per_capita_ppp_usd FLOAT,
            area_km2 FLOAT,
            transportation_mt FLOAT,
            total_emission_incl_lucf_mt FLOAT,
            total_emission_excl_lucf_mt FLOAT,
            other_fuel_combustion_mt FLOAT,
            manufacturing_construction_mt FLOAT,
            land_use_change_forestry_mt FLOAT,
            industrial_processes_mt FLOAT,
            fugitive_emissions_mt FLOAT,
            energy_mt FLOAT,
            electricity_heat_mt FLOAT,
            bunker_fuels_mt FLOAT,
            building_mt FLOAT,
            created_at TIMESTAMP DEFAULT NOW()
        );
        """))

        # Confirm table creation
        result = conn.execute(text(
            """SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name='co2_emissions');"""))
        print("Table exists:", result.scalar())