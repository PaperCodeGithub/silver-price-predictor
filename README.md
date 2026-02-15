# Silver Price Prediction Model

This project implements a multivariate time-series forecasting model using TensorFlow/Keras to predict Silver prices based on historical trends of both Silver and Gold.

## Project Description

Unlike standard regression models that treat time as a simple independent variable, this model uses a sliding window approach. It looks at the past 7 days of market activity to predict the next day's price, capturing short-term momentum and volatility that date-only models miss.

## Features

- Sliding Window Transformation: Converts time-series sequences into supervised learning data.
- Multivariate Input: Uses both Silver and Gold prices to provide better market context.
- Data Scaling: Implements StandardScaler to normalize features for faster neural network convergence.
- Evaluation Metrics: Uses Mean Absolute Percentage Error (MAPE) to provide a realistic accuracy score.

## Requirements

The following Python libraries are required:
- tensorflow
- pandas
- numpy
- scikit-learn
- matplotlib

Install them using:
pip install tensorflow pandas numpy scikit-learn matplotlib

## Dataset

The model expects a CSV file named `precious_metals_historical_data.csv` with the following columns:
- Date
- Silver_Price
- Gold_Price

## How It Works

1. Data Loading: Reads historical price data.
2. Windowing: A loop creates training samples where the input (X) is a flattened array of the last 7 days of Gold and Silver prices, and the target (y) is the current day's Silver price.
3. Train/Test Split: The data is split chronologically (first 80% for training, last 20% for testing) to prevent the model from "cheating" by seeing the future.
4. Model Architecture: A Sequential model with three Dense layers (64, 32, and 1 neuron) using ReLU activation.
5. Prediction: The model predicts scaled values which are then transformed back to original dollar amounts using inverse_transform.

## Results
The inclusion of the sliding window and correlated features (Gold) significantly reduces the Mean Absolute Error compared to simple regression models. The model effectively tracks the general trend and local fluctuations of the silver market.
plt.title('Silver Price Forecast')
plt.legend()
plt.show()
