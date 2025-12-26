import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Create dataset directly
data = {
    "area": [800, 1000, 1200, 1500, 1800, 2000, 2200],
    "bedrooms": [2, 2, 3, 3, 4, 4, 5],
    "bathrooms": [1, 2, 2, 3, 3, 4, 4],
    "price": [4000000, 5500000, 6500000, 8500000, 11000000, 13000000, 15000000]
}

df = pd.DataFrame(data)

print(df.head())

X = df.drop("price", axis=1)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

score = r2_score(y_test, predictions)
print("Model Accuracy:", score)

