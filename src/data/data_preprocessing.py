from typing import Tuple
import pandas as pd
import os
import numpy as np


import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer

import logging

logger = logging.getLogger("data_preprocessing")
logger.setLevel(logging.DEBUG)


logger_handler = logging.FileHandler("data_preprocessing.log")
logger.addHandler(logger_handler)

logger_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger_handler.setFormatter(logger_formatter)


nltk.download('wordnet')
nltk.download('stopwords')


# fetch the data from the raw folder

def fetch_data()-> Tuple[pd.DataFrame, pd.DataFrame]:
    try:
        train_data=pd.read_csv(os.path.join("data","raw","train_data.csv"))
        test_data=pd.read_csv(os.path.join("data","raw","test_data.csv"))
        logger.info("Train and test data loaded successfully.")
        return train_data, test_data
    except FileNotFoundError:
        logger.error("Train or test data file not found.")
        raise



# Preprocessing functions
def lemmatization(text:str)-> str:
    
    lemmatizer= WordNetLemmatizer()
    text = text.split()
    text=[lemmatizer.lemmatize(y) for y in text]

    return " " .join(text)

def remove_stop_words(text:str)-> str:
    stop_words = set(stopwords.words("english"))
    Text=[i for i in str(text).split() if i not in stop_words]
    return " ".join(Text)

def removing_numbers(text:str)-> str:
    text=''.join([i for i in text if not i.isdigit()])
    return text

def lower_case(text:str)-> str:

    text = text.split()
    text=[y.lower() for y in text]
    return " " .join(text)

def removing_punctuations(text:str)-> str:
    ## Remove punctuations
    text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,،-./:;<=>؟?@[\]^_`{|}~"""), ' ', text)
    text = text.replace('؛',"", )

    ## remove extra whitespace
    text = re.sub('\s+', ' ', text)
    text =  " ".join(text.split())
    return text.strip()

def removing_urls(text:str)-> str:
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def remove_small_sentences(df:pd.DataFrame)-> None:
    for i in range(len(df)):
        if len(df.text.iloc[i].split()) < 3:
            df.text.iloc[i] = np.nan

def normalize_text(df:pd.DataFrame)-> pd.DataFrame:
    df.content=df.content.apply(lambda content : lower_case(content))
    df.content=df.content.apply(lambda content : remove_stop_words(content))
    df.content=df.content.apply(lambda content : removing_numbers(content))
    df.content=df.content.apply(lambda content : removing_punctuations(content))
    df.content=df.content.apply(lambda content : removing_urls(content))
    df.content=df.content.apply(lambda content : lemmatization(content))
    return df


def save_processed_data(train_processed_data: pd.DataFrame, test_processed_data: pd.DataFrame)-> None:

    try:
        processed_data_path = os.path.join("data","processed")
        os.makedirs(processed_data_path, exist_ok=True) 
        train_processed_data.to_csv(os.path.join(processed_data_path, "train_processed_data.csv"), index=False)
        test_processed_data.to_csv(os.path.join(processed_data_path, "test_processed_data.csv"), index=False)
        logger.info("Processed data saved successfully.")
    except Exception as e:
        logger.error(f"Error occurred while saving processed data: {e}")    
        
    
def main():
    train_data, test_data = fetch_data()

    train_processed_data = normalize_text(train_data)
    test_processed_data = normalize_text(test_data)
    logger.info("Data preprocessing completed successfully.")
    
#   Store the processed data in the processed folder
    save_processed_data(train_processed_data, test_processed_data)

if __name__ == "__main__":
    main()