# from asyncssh import logger
import numpy as np
import pandas as pd

import os
import yaml
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer   

import logging
from typing import Tuple 


logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.DEBUG)

looger_handler = logging.FileHandler("feature_engineering.log")
logger.addHandler(looger_handler)       

logger_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
looger_handler.setFormatter(logger_formatter)

# fetch the data from the processed folder

def fetch_data()-> Tuple[pd.DataFrame, pd.DataFrame]:
    try:
        train_data=pd.read_csv(os.path.join("data","processed","train_processed_data.csv"))
        test_data=pd.read_csv(os.path.join("data","processed","test_processed_data.csv"))
        test_data.fillna(' ', inplace=True)
        train_data.fillna(' ', inplace=True)
        logger.info("Train and test data loaded successfully.")
        return train_data, test_data
    except FileNotFoundError:
        logger.error("Train or test data file not found.")
        raise

def load_params(param_file="params.yaml")-> int:
    try: 
        with open(param_file, "r") as file:
            params = yaml.safe_load(file)
        max_features = params["feature_engineering"]["max_features"]
        logger.debug(f"Loaded max_features parameter: {max_features}")
        return max_features
    except (FileNotFoundError, KeyError,yaml.YAMLError):
        logger.error("Invalid parameter file format or missing keys")
        raise



def apply_bow(train_data: pd.DataFrame, test_data: pd.DataFrame, max_features: int)-> Tuple[pd.DataFrame, pd.DataFrame]:
    X_train = train_data['content'].values
    X_test = test_data['content'].values

    y_train = train_data['sentiment'].values
    y_test = test_data['sentiment'].values

    vectorizer = CountVectorizer(max_features=max_features)

    # Fit the vectorizer on the training data and transform it
    X_train_bow = vectorizer.fit_transform(X_train)

    # Transform the test data using the same vectorizer
    X_test_bow = vectorizer.transform(X_test)

    train_df = pd.DataFrame(X_train_bow.toarray())
    test_df = pd.DataFrame(X_test_bow.toarray())

    train_df['label'] = y_train
    test_df['label'] = y_test
    
    logger.info("Bag of Words transformation applied successfully.")
    return train_df, test_df





# Save the transformed data to CSV files
def save_transformed_data(train_df: pd.DataFrame, test_df: pd.DataFrame)-> None:
    feature_engineered_path = os.path.join("data","feature_engineered")
    os.makedirs(feature_engineered_path, exist_ok=True)

    train_df.to_csv(os.path.join("data","feature_engineered","train_data_bow.csv"), index=False)
    test_df.to_csv(os.path.join("data","feature_engineered","test_data_bow.csv"), index=False)
    

def main():
    train_data, test_data = fetch_data()
    max_features = load_params()
    train_df, test_df = apply_bow(train_data, test_data, max_features)
    save_transformed_data(train_df, test_df)
    logger.info("Feature engineering completed successfully.")


if __name__ == "__main__":
    main()
