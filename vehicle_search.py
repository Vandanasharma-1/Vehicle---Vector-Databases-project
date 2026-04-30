import pandas as pd
import numpy as np
# import faiss
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize, MinMaxScaler


# 1. Dataset loading

def load_data(csv_path : str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df = df.dropna(subset=[
        'Brand', 'model', 'Transmission',
        'FuelType', 'Owner', 'Year', 'kmDriven', 'AskPrice'
    ])

    df = df.reset_index(drop=True)
    print(f"Loaded Dataset {len(df)})")

    return df

# 2. 
def build_descriptions(df: pd.DataFrame) -> pd.DataFrame:
    def row_to_text(row):
        return(
            f"{row['Brand']} {row['model']} car"
            f"{int(row['Year'])} model"
            f"{row['FuelType']} fuel"
            f"{row['Transmission']} transmission"
            f"{row['Owner']} owner"
            f"driven {row['kmDriven']}"
            f"price {row['AskPrice']}"
        )
    df['description'] = df.apply(row_to_text, axis = 1)
    print(f"Sample description:\n{df['description'].iloc[0]}")
    return df

# 3. 

