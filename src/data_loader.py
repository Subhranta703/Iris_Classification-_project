import pandas as pd

def load_data(path="data/iris.csv"):
    """Load Iris dataset"""
    df = pd.read_csv(path)
    return df
