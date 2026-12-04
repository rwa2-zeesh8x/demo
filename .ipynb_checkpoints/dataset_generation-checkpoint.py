import pandas as pd
import numpy as np
np.random.seed(42)
n = 500











data = {
    "Area": np.random.randint(500, 4000, n),
    "Bedrooms": np.random.randint(1, 6, n),
    "Bathrooms": np.random.randint(1, 5, n),
    "Age": np.random.randint(0, 30, n),
    "Location": np.random.choice(
        ["Ahmedabad", "Surat", "Vadodara"],
        n
    )
}

df = pd.DataFrame(data)

location_price = {
    "Ahmedabad": 15,
    "Surat": 12,
    "Vadodara": 10
}

df["Price"] = (
    df["Area"] * 0.012
    + df["Bedrooms"] * 3
    + df["Bathrooms"] * 2
    - df["Age"] * 0.4
    + df["Location"].map(location_price)
    + np.random.normal(0, 5, n)
)

df["Price"] = df["Price"].clip(lower=10)

df.to_csv("house_data.csv", index=False)

print("Dataset generated successfully!")
print(df.head())