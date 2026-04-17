import pandas as pd
import numpy as np

df = pd.read_csv('coin_Bitcoin (1).csv')

print(df.head())

df = df.drop(columns=['SNo','Name','Symbol','Marketcap'])
print(df.head())

print(df.info())
print(df.isnull().sum())

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(by='Date')

df['Returns'] = df['Close'].pct_change()
df['Volatility'] = df['Returns'].rolling(7).std()
df['MA'] = df['Close'].rolling(7).mean()
df['High_low'] = df['High'] - df['Low']
df['Volume_change'] = df['Volume'].pct_change()

from ta.momentum import RSIIndicator
df['RSI'] = RSIIndicator(close=df['Close']).rsi()

print(df.head())

print("Before dropna:")
print(df.isnull().sum())

df = df.dropna().reset_index(drop=True)

print("After dropna:")
print(df.isnull().sum())

print(df.shape)

print(df['Date'].min())
print(df['Date'].max())

df.columns

X=df[['High', 'Low', 'Open', 'Close', 'Volume', 'Returns', 'MA', 'High_low', 'Volume_change', 'RSI']]
Y=df['Volatility']

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, shuffle=False
)

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

X_train = X_train.fillna(X_train.mean())
X_test = X_test.fillna(X_test.mean())

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.linear_model import LinearRegression
lr=LinearRegression()
lr.fit(X_train,Y_train)


y_pred_lr=lr.predict(X_test)

from sklearn.ensemble import RandomForestRegressor
rf=RandomForestRegressor()
rf.fit(X_train,Y_train)

y_pred_rf=rf.predict(X_test)


from xgboost import XGBRegressor
xgb=XGBRegressor()
xgb.fit(X_train,Y_train)

y_pred_xgb=xgb.predict(X_test)

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

def evaluate(Y_test, y_pred_lr):
    mae = mean_absolute_error(Y_test, y_pred_lr)
    rmse = np.sqrt(mean_squared_error(Y_test, y_pred_lr))
    r2 = r2_score(Y_test, y_pred_lr)
    return mae, rmse, r2

print("Linear Regression:", evaluate(Y_test, y_pred_lr))

def evaluate(Y_test, y_pred_rf):
    mae = mean_absolute_error(Y_test, y_pred_rf)
    rmse = np.sqrt(mean_squared_error(Y_test, y_pred_rf))
    r2 = r2_score(Y_test, y_pred_rf)
    return mae, rmse, r2
print("Random Forest:", evaluate(Y_test, y_pred_rf))

def evaluate(Y_test, y_pred_xgb):
    mae = mean_absolute_error(Y_test, y_pred_xgb)
    rmse = np.sqrt(mean_squared_error(Y_test, y_pred_xgb))
    r2 = r2_score(Y_test, y_pred_xgb)
    return mae, rmse, r2

print("XGBoost:", evaluate(Y_test, y_pred_xgb))

print("Linear Regression:", evaluate(Y_test, y_pred_lr))
print("Random Forest:", evaluate(Y_test, y_pred_rf))
print("XGBoost:", evaluate(Y_test, y_pred_xgb))


import pickle

# after training
pickle.dump(lr, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))


