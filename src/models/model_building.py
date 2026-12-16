import numpy as np
import pandas as pd

import os
import pickle
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import logging
from typing import Tuple


# ====================================================================================
# Logger setup for model_building.py
logger = logging.getLogger("model_building") 
logger.setLevel(logging.DEBUG) 

logger_handler= logging.FileHandler("model_building.log")
logger.addHandler(logger_handler)

logger_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger_handler.setFormatter(logger_formatter)




# fetch the data from the feature_engineered folder

def fetch_data()-> pd.DataFrame:
    
    try:
        train_data=pd.read_csv(os.path.join("data","feature_engineered","train_data_bow.csv"))
        logger.info("Train data loaded successfully.")
        return train_data
    except FileNotFoundError:
        logger.error("Train data file not found.")
        raise

def split_X_Y_Train(train_data:pd.DataFrame)-> Tuple[np.ndarray, np.ndarray]:


    X_train = train_data.iloc[:,0:-1].values
    y_train = train_data.iloc[:,-1].values
    
    return X_train, y_train

def build_model(X_train: np.ndarray, y_train: np.ndarray)-> xgb.XGBClassifier:

# Train the XGBoost model
    try:
        xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
        xgb_model.fit(X_train, y_train)
        logger.info("XGBoost model trained successfully.")
    except Exception as e:
        logger.error(f"Error occurred while training XGBoost model: {e}")
        raise
    return xgb_model

# Save the trained model to a file
def save_model(xgb_model: xgb.XGBClassifier):
    try:
        os.makedirs("models", exist_ok=True)
        pickle.dump(xgb_model, open(os.path.join("models","xgb_model.pkl"), "wb"))
        logger.info("Model saved successfully.")    
    except Exception as e:
        logger.error(f"Error occurred while saving the model: {e}")
        raise

    


def main():
    train_data=fetch_data()
    X_train, y_train = split_X_Y_Train(train_data)
    xgb_model = build_model(X_train,y_train)
    save_model(xgb_model)
    logger.info("Model building and saving completed successfully.")
    
    
if __name__ == "__main__":
    main()