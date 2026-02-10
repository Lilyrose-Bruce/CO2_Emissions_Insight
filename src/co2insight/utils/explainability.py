import shap
import pandas as pd
import numpy as np
import os
import joblib

def compute_shap(model,X_train, X_test):
    explainer = shap.TreeExplainer(model,X_train)
    shap_values = explainer(X_test)
    return shap_values

def summarize_global_importance(shap_values,X_test,save_path):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    shap_df = pd.DataFrame({'feature':X_test.columns,'mean_abs_shap': mean_abs})
    shap_df = shap_df.sort_values('mean_abs_shap',ascending = False)
    shap_df.to_csv(save_path,index=False)
    return shap_df

def summarize_country_importance(shap_values,X_test,save_dir):
    df = pd.read_csv("C:/CO2 emissions insight/data/cleaned/cleaned_co2_emissions_data.csv")
    shap_vals_df = pd.DataFrame(shap_values.values, columns=X_test.columns)
    shap_vals_df["country"] = df.loc[X_test.index, "country"].values

    long_shap = shap_vals_df.melt(
        id_vars = 'country',
        var_name = 'feature',
        value_name = 'shap_value'
    )    

    shap_country = (
        long_shap
        .assign(abs_shap=lambda d: d['shap_value'].abs())
        .groupby(['country', 'feature'])['abs_shap']
        .mean()
        .reset_index()
        .sort_values(['country', 'abs_shap'], ascending=[True, False])
        )
    
    #unique_countries = df["country"]
    save_path = os.path.join(save_dir, "country_shap.csv")
    shap_country.to_csv(save_path,index=False)
    return shap_country


 
