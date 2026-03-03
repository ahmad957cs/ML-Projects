# src/data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(filepath):
    """
    Load dataset from CSV file.
    """
    df = pd.read_csv(filepath)
    return df


def preprocess_data(df, drop_newspaper=False, test_size=0.2, random_state=42):
    """
    Preprocess dataset and split into train-test sets.
    """

    # Feature selection
    if drop_newspaper:
        X = df[['TV', 'Radio']]
    else:
        X = df[['TV', 'Radio', 'Newspaper']]

    y = df['Sales']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test