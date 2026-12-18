import random
from datetime import date, timedelta
import pandas as pd

random.seed(42)

regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Apparel", "Home", "Groceries", "Accessories"]
salespeople = ["Aarav", "Diya", "Rohan", "Meera", "Kabir", "Ananya"]

start_date = date(2025, 1, 1)
rows = []

for i in range(1, 251):  # creates 250 rows (minimum required is 200)
    d = start_date + timedelta(days=random.randint(0, 180))
    rows.append({
        "order_id": f"ORD-{1000 + i}",
        "order_date": d.isoformat(),
        "region": random.choice(regions),
        "product_category": random.choice(categories),
        "units": random.randint(1, 25),
        "unit_price": random.choice([250, 500, 800, 1200, 1500, 2500, 4000]),
        "salesperson": random.choice(salespeople),
    })

df = pd.DataFrame(rows)
df.to_csv("data/sales_transactions.csv", index=False)
print("Saved 250 rows to data/sales_transactions.csv")