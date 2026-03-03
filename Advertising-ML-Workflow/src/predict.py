# src/predict.py

import pandas as pd


def predict_sales(model, tv, radio, newspaper=None):
    """
    Predict sales using proper feature names.
    """

    if newspaper is not None:
        input_data = pd.DataFrame(
            [[tv, radio, newspaper]],
            columns=['TV', 'Radio', 'Newspaper']
        )
    else:
        input_data = pd.DataFrame(
            [[tv, radio]],
            columns=['TV', 'Radio']
        )

    prediction = model.predict(input_data)

    return prediction[0]