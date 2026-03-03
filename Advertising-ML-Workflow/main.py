# main.py

from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train_regression_model, save_model
from src.evaluate_model import evaluate_model, plot_actual_vs_predicted, plot_3d_relationship
from src.predict import predict_sales

# Load dataset
df = load_data("data/advertising.csv")

# =========================
# MODEL 1: All Features
# =========================

X_train, X_test, y_train, y_test = preprocess_data(df)

model_full = train_regression_model(X_train, y_train)

mse_full, rmse_full, r2_full, predictions_full = evaluate_model(model_full, X_test, y_test)

print("\n--- Model With All Features ---")
print("MSE:", mse_full)
print("RMSE:", rmse_full)
print("R2:", r2_full)

# Required Predictions
pred1 = predict_sales(model_full, 150, 25, 20)
pred2 = predict_sales(model_full, 50, 10, 5)

print("\nPrediction 1 (150,25,20):", pred1)
print("Prediction 2 (50,10,5):", pred2)

# Plot
plot_actual_vs_predicted(y_test, predictions_full)
plot_3d_relationship(df)

# =========================
# MODEL 2: Without Newspaper
# =========================

X_train2, X_test2, y_train2, y_test2 = preprocess_data(df, drop_newspaper=True)

model_reduced = train_regression_model(X_train2, y_train2)

mse_red, rmse_red, r2_red, predictions_red = evaluate_model(model_reduced, X_test2, y_test2)

print("\n--- Model Without Newspaper ---")
print("MSE:", mse_red)
print("RMSE:", rmse_red)
print("R2:", r2_red)

# Save best model
save_model(model_full, "models/regression_model.pkl")

# Print Regression Equation
print("\nRegression Equation:")
intercept = model_full.intercept_
coeffs = model_full.coef_

print(f"Sales = {intercept:.3f} "
      f"+ {coeffs[0]:.3f}(TV) "
      f"+ {coeffs[1]:.3f}(Radio) "
      f"+ {coeffs[2]:.3f}(Newspaper)")