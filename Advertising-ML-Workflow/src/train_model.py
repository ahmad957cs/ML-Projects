# src/train_model.py

from sklearn.linear_model import LinearRegression
import joblib


def train_regression_model(X_train, y_train):
    """
    Train Multiple Linear Regression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def save_model(model, filepath):
    """
    Save trained model.
    """
    joblib.dump(model, filepath)