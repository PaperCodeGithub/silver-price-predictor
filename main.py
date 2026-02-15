import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

df = pd.read_csv("precious_metals_historical_data.csv")
data = df[['Silver_Price', 'Gold_Price']].values # Gold and Silver follow trends taking both to increase data size

window_size = 7
X, y = [], []
for i in range(window_size, len(data)):
    X.append(data[i-window_size:i].flatten())
    y.append(data[i, 0])

X, y = np.array(X), np.array(y).reshape(-1, 1)

split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

scaler_x = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_x.fit_transform(X_train)
X_test = scaler_x.transform(X_test)
y_train = scaler_y.fit_transform(y_train)
y_test = scaler_y.transform(y_test)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(X.shape[1],)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_actual = scaler_y.inverse_transform(y_test)

plt.figure(figsize=(12, 6))
plt.plot(y_actual, label='Actual Silver Price', color='blue', alpha=0.6)
plt.plot(y_pred, label='Windowed Prediction', color='red', linestyle='--')
plt.title('Silver Price Prediction')
plt.ylabel('Price ($)')
plt.legend()
plt.show()

error = np.mean(np.abs(y_actual - y_pred))
percentage_error = np.mean(np.abs((y_actual - y_pred) / y_pred))
print(f"Average Error: ${error:.2f}")
print(f"Percentage Error: ${percentage_error:.2f}%")
mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100
accuracy = 100 - mape
print(f"Model Accuracy: {accuracy:.2f}%")