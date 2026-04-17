import streamlit as st
import pandas as pd
import numpy as np
import pickle
from ta.momentum import RSIIndicator

# ---------------- LOAD ----------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

df = pd.read_csv("coin_Bitcoin (1).csv")

# ---------------- SAME PREPROCESSING ----------------
df = df.drop(columns=['SNo','Name','Symbol','Marketcap'])
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(by='Date')

df['Returns'] = df['Close'].pct_change()
df['Volatility'] = df['Returns'].rolling(7).std()
df['MA'] = df['Close'].rolling(7).mean()
df['High_low'] = df['High'] - df['Low']
df['Volume_change'] = df['Volume'].pct_change()
df['RSI'] = RSIIndicator(close=df['Close']).rsi()

df = df.dropna().reset_index(drop=True)

# ---------------- UI ----------------
st.title("Bitcoin Volatility Predictor")

row_index = st.slider("Select Day", 0, len(df)-1, len(df)-1)

row = df.iloc[row_index]

# ---------------- PREDICTION ----------------
features = ['High','Low','Open','Close','Volume',
            'Returns','MA','High_low','Volume_change','RSI']

input_data = np.array([row[features]])
scaled = scaler.transform(input_data)
prediction = model.predict(scaled)[0]

# ---------------- OUTPUT ----------------
st.metric("Predicted Volatility", round(prediction, 5))
st.metric("Actual Volatility", round(row["Volatility"], 5))

st.write("Selected Date:", row["Date"])