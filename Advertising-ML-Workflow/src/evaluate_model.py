# src/evaluate_model.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance.
    """

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    return mse, rmse, r2, predictions


def plot_actual_vs_predicted(y_test, predictions):
    """
    Plot Actual vs Predicted Sales.
    """

    plt.figure()
    plt.scatter(y_test, predictions)
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.title("Actual vs Predicted Sales")

    # Diagonal line
    min_val = min(y_test.min(), predictions.min())
    max_val = max(y_test.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val])

    plt.savefig('actual_vs_predicted.png')
    plt.close()


def plot_3d_relationship(df):
    """
    3D plot: TV, Radio vs Sales
    """

    from mpl_toolkits.mplot3d import Axes3D  # required for 3D

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(df['TV'], df['Radio'], df['Sales'])

    ax.set_xlabel("TV")
    ax.set_ylabel("Radio")
    ax.set_zlabel("Sales")
    ax.set_title("3D Relationship: TV & Radio vs Sales")

    plt.savefig('3d_relationship.png')
    plt.close()