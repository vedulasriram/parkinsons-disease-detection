import pandas as pd

def load_data(filepath):
    """
    Loads the Parkinson's dataset from UCI repository format.
    """
    df = pd.read_csv(filepath)
    return df
