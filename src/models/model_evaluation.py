from typing import Tuple

import numpy as np
import pandas as pd

import os
import pickle
import json 

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score

import logging

logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.DEBUG)

logger_handler = logging.FileHandler("model_evaluation.log")
logger.addHandler(logger_handler)

logger_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger_handler.setFormatter(logger_formatter)


def load_model(model_path: str)-> object:
    try:
        model = pickle.load(open(model_path, "rb"))
        logger.info(f"Model loaded successfully from {model_path}.")
        return model
    except FileNotFoundError:
        logger.error(f"Model file not found at {model_path}.")
        raise
    except Exception as e:
        logger.error(f"Error loading model from {model_path}: {e}")
        raise


def load_test_data(test_data_path: str)-> Tuple[np.ndarray, np.ndarray]:
    try:
        test_data = pd.read_csv(test_data_path)
        X_test = test_data.iloc[:, 0:-1].values
        y_test = test_data.iloc[:, -1].values
        logger.info(f"Test data loaded successfully from {test_data_path}.")
        return X_test, y_test
    except FileNotFoundError:
        logger.error(f"Test data file not found at {test_data_path}.")
        raise
    except Exception as e:
        logger.error(f"Error loading test data from {test_data_path}: {e}")
        raise
    
    

# Make predictions

def perform_evaluation(clf, X_test_bow: np.ndarray, y_test: np.ndarray)-> dict:
    try:
        y_pred = clf.predict(X_test_bow)
        y_pred_proba = clf.predict_proba(X_test_bow)[:, 1]

        # Calculate evaluation metrics
        accuracy= accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "auc": auc
        }

        logger.info("Model evaluation completed successfully.")
        return metrics
    except Exception as e:
        logger.error(f"Error during model evaluation: {e}")
        raise

def save_metrics(metrics: dict, metrics_path: str)-> None:
    try:
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Metrics saved successfully to {metrics_path}.")
    except Exception as e:
        logger.error(f"Error saving metrics to {metrics_path}: {e}")
        raise
    

def main():
    clf = load_model(os.path.join("models","xgb_model.pkl")) 
    
    X_test, y_test = load_test_data(os.path.join("data","feature_engineered","test_data_bow.csv"))
    
    performance_metrics = perform_evaluation(clf, X_test, y_test)
    save_metrics(performance_metrics, os.path.join("reports","metrics.json"))



if __name__ == "__main__":
    main()