import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import logging
import os
from sklearn.preprocessing import OrdinalEncoder

logger = logging.getLogger(__name__)

def encode_categoricals(df):
    cat_cols = ['country', 'sub_region', 'code']
    
    encoder = OrdinalEncoder()
    df[cat_cols] = encoder.fit_transform(df[cat_cols])
    
    return df, encoder

def train_test_split_rf(df):
    all_train=[]
    all_test =[]

    for country, df_country in df.groupby('country'):
        df_country = df_country.sort_values('year')
        train = df_country.iloc[:-3]
        test = df_country.iloc[-3:]
        all_train.append(train)
        all_test.append(test)
    
    train_df = pd.concat(all_train)
    test_df = pd.concat(all_test)

    X_train = train_df.drop('total_co2_emission_including_lucf_mt', axis=1)
    y_train = train_df['total_co2_emission_including_lucf_mt']

    X_test = test_df.drop('total_co2_emission_including_lucf_mt', axis=1)
    y_test = test_df['total_co2_emission_including_lucf_mt']

    return X_train, X_test, y_train, y_test

def train_rf(df,model_dir):
    df, encoder = encode_categoricals(df)

    X_train, X_test, y_train, y_test = train_test_split_rf(df)

    rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
    rf_model.fit(X_train,y_train)

    model_path = os.path.join(model_dir, "rf.joblib")
    encoder_path = os.path.join(model_dir, "encoder.joblib")

    joblib.dump(encoder, encoder_path)
    joblib.dump(rf_model, model_path)

    y_pred = rf_model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test,y_pred))

    logger.info(f"Trained Random Forest Model with:\nR2: {r2} \n RMSE: {rmse}")

    return rf_model