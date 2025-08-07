import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import timedelta

# title
st.title("Stock Price Prediction")


file_path = "project_csv.csv"


# Load and filter data once
data = pd.read_csv(file_path)

company=st.selectbox("select the company",data["Brand_Name"].unique())
data = data[data["Brand_Name"] == company]

data['Date'] = pd.to_datetime(data['Date'], utc=True)
data = data.sort_values('Date').reset_index(drop=True)




# Create lag features
lag_days = 30
for lag in range(1, lag_days + 1):
    data[f'lag_{lag}'] = data['Close'].shift(lag)
data = data.dropna()


feature_cols = [f'lag_{i}' for i in range(1, lag_days + 1)]
X = data[feature_cols]
y = data['Close']



# Split for train/test
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]


# ------------------ Linear Regression ------------------
def line_reg(X_train, y_train):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    r2_lr = r2_score(y_test, y_pred_lr) * 100
    st.write("\nLinear Regression Model with 30-Day Lag Features\n")
    st.write("Evaluation Metrics on Test Set:")
    st.write("RMSE:",rmse_lr)
    st.write(f"MAE:",mae_lr)
    st.write(f"R² Score:",r2_lr,"%")

    # Forecast next 30 days for Linear Regression
    last_known_lr = data['Close'].iloc[-30:].values
    future_preds_lr = []

    for _ in range(30):
        input_df = pd.DataFrame([last_known_lr[-30:]], columns=feature_cols)
        next_price = lr.predict(input_df)[0]
        future_preds_lr.append(next_price)
        last_known_lr = np.append(last_known_lr, next_price)

    last_date = data['Date'].iloc[-1]
    future_dates = [last_date + timedelta(days=i+1) for i in range(30)]
    
    if st.button("show linear prediction Graph"):
        plt.figure(figsize=(12, 6))
        plt.plot(data['Date'], data['Close'], label='Historical (apple)')
        plt.plot(future_dates, future_preds_lr, label='30-Day Forecast (LR)', color='orange')
        plt.xlabel('Date')
        plt.ylabel('Close Price')
        plt.title('apple Stock Price Forecast for Next 30 Days (Linear Regression)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        st.pyplot(plt)
    

# ------------------ Random Forest ------------------
def RandomForest(X_train, y_train):
    # Prepare data
    X_rf = X.values
    y_rf = y.values

    # Scale features and target
    scaler_X_rf = MinMaxScaler()
    scaler_y_rf = MinMaxScaler()
    X_scaled_rf = scaler_X_rf.fit_transform(X_rf)
    y_scaled_rf = scaler_y_rf.fit_transform(y_rf.reshape(-1,1)).ravel()

    # Train RF
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_scaled_rf, y_scaled_rf)
    y_pred_rf_scaled = rf.predict(X_scaled_rf)
    r2_rf = r2_score(y_scaled_rf, y_pred_rf_scaled)
    st.write("  RandomForestRegressor with 30-Day Lag Features  ")
    st.write("R² Score on Training Data: ",r2_rf*100,"%")
    

    # Recursive forecasting
    last_known_rf = data['Close'].iloc[-30:].tolist()
    future_preds_rf = []
    last_date_rf = data['Date'].iloc[-1]

    for i in range(30):
        input_array = np.array(last_known_rf[-30:]).reshape(1, -1)
        input_scaled = scaler_X_rf.transform(input_array)
        next_scaled = rf.predict(input_scaled)[0]
        next_price = scaler_y_rf.inverse_transform([[next_scaled]])[0,0]
        future_preds_rf.append(next_price)
        last_known_rf.append(next_price)

    future_dates_rf = [last_date_rf + timedelta(days=i+1) for i in range(30)]
    
    if st.button(" Show Random Forest Prediction Graph "):
        plt.figure(figsize=(12, 6))
        plt.plot(data['Date'], data['Close'], label='Historical (Apple)', color='blue')
        plt.plot(future_dates_rf, future_preds_rf, label='30-Day Forecast (RF)', color='red')
        plt.axvline(x=last_date_rf, color='gray', linestyle='--', label='Forecast Start')
        plt.title('Apple Stock Price Prediction for Next 30 Days (Random Forest)')
        plt.xlabel('Date')
        plt.ylabel('Close Price')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(plt)

# ------------------ XGBoost ------------------
def XGBOOST(X_train, y_train):
    X_xgb = X.values
    y_xgb = y.values

    scaler_X_xgb = MinMaxScaler()
    scaler_y_xgb = MinMaxScaler()
    X_scaled_xgb = scaler_X_xgb.fit_transform(X_xgb)
    y_scaled_xgb = scaler_y_xgb.fit_transform(y_xgb.reshape(-1,1)).ravel()

    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
    xgb.fit(X_scaled_xgb, y_scaled_xgb)
    y_pred_xgb_scaled = xgb.predict(X_scaled_xgb)
    r2_xgb = r2_score(y_scaled_xgb, y_pred_xgb_scaled)
    st.write("\nXGBoostRegressor with 30-Day Lag Features\n")
    st.write(f"R² Score on Training Data: {r2_xgb:.4f} ({r2_xgb*100:.2f}%)")

    # Recursive forecast
    last_known_xgb = data['Close'].iloc[-30:].tolist()
    future_preds_xgb = []
    last_date_xgb = data['Date'].iloc[-1]

    for i in range(30):
        input_array = np.array(last_known_xgb[-30:]).reshape(1, -1)
        input_scaled = scaler_X_xgb.transform(input_array)
        next_scaled = xgb.predict(input_scaled)[0]
        next_price = scaler_y_xgb.inverse_transform([[next_scaled]])[0,0]
        future_preds_xgb.append(next_price)
        last_known_xgb.append(next_price)

    future_dates_xgb = [last_date_xgb + timedelta(days=i+1) for i in range(30)]
    if st.button(" Show XGBOOST Prediction Graph "):
        plt.figure(figsize=(12, 6))
        plt.plot(data['Date'], data['Close'], label='Historical (Apple)', color='blue')
        plt.plot(future_dates_xgb, future_preds_xgb, label='30-Day Forecast (XGBoost)', color='green')
        plt.axvline(x=last_date_xgb, color='gray', linestyle='--', label='Forecast Start')
        plt.title('Apple Stock Price Prediction for Next 30 Days (XGBoost)')
        plt.xlabel('Date')
        plt.ylabel('Close Price')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(plt)

select=st.selectbox("Slect one model",["None","Linear Regression","Randomforest Regression","XGBOOST Regression"])
if select=="Linear Regression":
    line_reg(X_train, y_train)
elif select=="Randomforest Regression":
    RandomForest(X_train, y_train)
elif select=="XGBOOST Regression":
    XGBOOST(X_train, y_train)
    
