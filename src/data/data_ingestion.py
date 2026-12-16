
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
from typing import List, Tuple
import logging


# Set up logging
logger = logging.getLogger("data_ingestion")
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)

logger.addHandler(console_handler)
# ----------------------------------------------------

file_handler = logging.FileHandler("data_ingestion.log")
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

logger.addHandler(file_handler)


def load_params(param_file="params.yaml")-> float:
    
    try: 
        with open(param_file, "r") as file:
            params = yaml.safe_load(file)
        test_size = params["data_ingestion"]["test_size"]
        logger.debug(f"Loaded test_size parameter: {test_size}")
        return test_size
    except (FileNotFoundError, KeyError,yaml.YAMLError):
        logger.error("Invalid parameter file format or missing keys")
        raise 

def read_data(url: str)-> pd.DataFrame:
    try:
        df = pd.read_csv(url)
        return df
    except Exception as e:
        logger.error(f"Error reading data from {url}: {e}")
        raise

def process_data(df: pd.DataFrame)-> pd.DataFrame:
    
    try: 
        df.drop(columns=['tweet_id'], inplace=True)
    except KeyError:    
        logger.error("Column 'tweet_id' not found in the DataFrame")
        raise

    try:
            
        final_df = df[df['sentiment'].isin(['happiness', 'sadness'])].copy()

        # Convert sentiment labels into numerical values
        final_df['sentiment'] = final_df['sentiment'].map({
            'happiness': 1,
            'sadness': 0
        })
        
        return final_df
    except Exception as e:
        logger.error(f"Error processing data: {e}")
        raise

def save_data(data_path: str, train_data: pd.DataFrame, test_data: pd.DataFrame)-> None:
    
    os.makedirs(data_path, exist_ok=True)

    train_data.to_csv(
        os.path.join(data_path, "train_data.csv"),
        index=False
    )

    test_data.to_csv(
        os.path.join(data_path, "test_data.csv"),
        index=False
    )
    

def split_data(final_df: pd.DataFrame, test_size: float)-> Tuple[pd.DataFrame, pd.DataFrame]:
    train_data, test_data = train_test_split(
        final_df,
        test_size=test_size,
        random_state=42
    )
    return train_data, test_data

def main():
    test_size = load_params()
    try:
        df = read_data(
            'https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv'
        )
    except ValueError as e:
        logger.error(e)
        return

    final_df = process_data(df)

    train_data, test_data = split_data(final_df, test_size)

    data_path = os.path.join("data", "raw")
    save_data(data_path, train_data, test_data)

if __name__ == "__main__":
    main()
