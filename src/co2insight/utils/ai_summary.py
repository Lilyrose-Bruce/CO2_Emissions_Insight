import os
import json
import pandas as pd
from pathlib import Path
from datetime import datetime
import torch
from transformers import pipeline, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
save_dir = PROJECT_ROOT / "data" / "ai_cache"

#Initialize with specific parameters
generator = pipeline(
    "text2text-generation", 
    model="google/flan-t5-base",
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base"),
    device=0 if torch.cuda.is_available() else -1
    )

def generate_dynamic_summary(country, forecast_df, shap_df):
    #Generate or retrieve AI summary for a country from cache.

    # create cache file per country
    cache_file = os.path.join(save_dir, f"{country.lower().replace(' ', '_')}_summary.json")

    # check if cache exists and is fresh
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            cached = json.load(f)
        if (datetime.now() - datetime.fromisoformat(cached["timestamp"])).days < 7:
            return cached["summary"]
    
    #prepare data
    country_forecast = forecast_df[forecast_df["country"]==country]
    if country_forecast.empty:
        return f"No forecast data available for {country}."
    
    shap_df["country"] = shap_df["country"].str.strip()
    country_key = country.strip()

    latest_forecast = country_forecast['predicted_co2_emission_including_lucf(mt)'].iloc[-1]
    top_feats = (shap_df[shap_df["country"] == country_key].sort_values(by="abs_shap", ascending=False).head(3)["feature"].tolist())
    
    def clean_feature_name(feature):
        #Convert feature names to readable format
        feature = feature.replace('_', ' ')

        # Add common transformations
        if 'gdp' in feature.lower():
            feature = feature.replace('gdp', 'GDP')
        if 'pop' in feature.lower():
            feature = feature.replace('pop', 'population')
        if 'co2' in feature.lower():
            feature = feature.replace('co2', 'CO₂')
        return feature.title()
    
    cleaned_features = [clean_feature_name(f) for f in top_feats] if top_feats else ["insufficient data"]
    top_feats_text = ", ".join(cleaned_features[:-1]) + f", and {cleaned_features[-1]}" if len(cleaned_features) > 1 else cleaned_features[0]


    prompt = f"""Write an analytical paragraph about CO₂ emissions in {country}.
    Context:
    - Forecasted CO₂ emissions: {latest_forecast:.2f} million metric tons
    - Key influencing factors: {top_feats_text}

    Instructions:
    Write 3-5 sentences that:
    1. State the current emissions forecast
    2. Explain how the mentioned factors influence emissions
    3. Discuss implications for future emission trends
    4. Provide actionable insights

    Write in a professional, analytical tone suitable for policymakers.
    """

    try:
        result = generator(
            prompt, 
            max_length=200,
            min_length=80, 
            do_sample=True, 
            temperature=0.8, 
            top_p=0.9,
            top_k=50,
            num_beams=4,
            repetition_penalty=1.3,
            length_penalty=1.0,
            no_repeat_ngram_size=4,
            early_stopping=True,
            num_return_sequences=1
        )
        
        summary = result[0]["generated_text"]

    except Exception as e:
        summary = f"Error generating summary: {e}"

    # save to cache
    with open(cache_file, "w") as f:
        json.dump({
            "country": country,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
            "forecast": float(latest_forecast),
            "features": top_feats
        }, f, indent=2)

    return summary

