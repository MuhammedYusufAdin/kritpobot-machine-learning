import yfinance as yf
import numpy as np
from sklearn.linear_model import LinearRegression

# ----- Ayarlar -----
TICKER = "BTC-USD"      # Hisse/kripto sembolü
LOOKBACK_DAYS = 5
PERIOD = "60d"       # Son 60 gün

# ----- Veri indirme -----
df = yf.download(TICKER, period=PERIOD, interval="1d")
df = df[['Close']].dropna()

prices = df['Close'].values

# ----- Feature/Target oluşturma -----
X = []
y = []

for i in range(len(prices) - LOOKBACK_DAYS):
    X.append(prices[i:i+LOOKBACK_DAYS].flatten())
    y.append(prices[i+LOOKBACK_DAYS])

X = np.array(X)
y = np.array(y)

# ----- Model eğitme -----
model = LinearRegression()
model.fit(X, y)

# ----- Sonraki günü tahmin -----
last_days = prices[-LOOKBACK_DAYS:].flatten()
predicted_price = float(model.predict([last_days])[0])  # DİKKAT: float() ekledik

print(f"--- {TICKER} Tahmini ---")
print(f"Son {LOOKBACK_DAYS} gün fiyatları: {last_days}")
print(f"Yarın tahmini fiyat: {predicted_price:.2f}")

# ----- Basit AL/SAT kararı -----
if predicted_price > last_days[-1]:
    print("Tahmin: Fiyat artacak → AL")
elif predicted_price < last_days[-1]:
    print("Tahmin: Fiyat düşecek → SAT")
else:
    print("Tahmin: Fiyat değişmeyecek → BEKLE")
