import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

brands = ['Apple', 'Samsung', 'Dell', 'HP', 'Lenovo', 'OnePlus', 'Xiaomi', 'Asus', 'Acer', 'Sony']
gadget_types = ['mobile', 'laptop', 'tablet']
conditions = ['Excellent', 'Good', 'Fair', 'Poor']
processors = ['Intel i3', 'Intel i5', 'Intel i7', 'AMD Ryzen 5', 'AMD Ryzen 7', 'Snapdragon 888', 'Apple M1', 'MediaTek Helio']

condition_map = {'Excellent': 4, 'Good': 3, 'Fair': 2, 'Poor': 1}
brand_premium = {'Apple': 1.4, 'Samsung': 1.2, 'Dell': 1.1, 'HP': 1.0, 'Lenovo': 1.05,
                 'OnePlus': 1.1, 'Xiaomi': 0.9, 'Asus': 1.0, 'Acer': 0.95, 'Sony': 1.15}
processor_score = {'Intel i3': 1.0, 'Intel i5': 1.2, 'Intel i7': 1.5, 'AMD Ryzen 5': 1.2,
                   'AMD Ryzen 7': 1.4, 'Snapdragon 888': 1.3, 'Apple M1': 1.6, 'MediaTek Helio': 0.9}
type_base = {'mobile': 30000, 'laptop': 60000, 'tablet': 35000}

rows = []
for _ in range(2000):
    brand = random.choice(brands)
    gtype = random.choice(gadget_types)
    age = round(random.uniform(0.5, 6), 1)
    usage = round(random.uniform(1, 12), 1)
    condition = random.choice(conditions)
    ram = random.choice([4, 6, 8, 12, 16, 32])
    storage = random.choice([64, 128, 256, 512, 1024])
    processor = random.choice(processors)
    battery = random.randint(40, 100)
    original_price = random.randint(15000, 200000)

    base = type_base[gtype]
    resale = (
        base
        * brand_premium[brand]
        * processor_score[processor]
        * (condition_map[condition] / 4)
        * (1 - 0.12 * age)
        * (1 - 0.01 * usage)
        * (ram / 8) ** 0.3
        * (storage / 256) ** 0.2
        * (battery / 100) ** 0.5
        * (original_price / 60000) ** 0.6
    )
    resale = max(1000, resale + np.random.normal(0, 1500))

    rows.append([brand, gtype, age, usage, condition, ram, storage, processor,
                 battery, original_price, round(resale, 2)])

df = pd.DataFrame(rows, columns=[
    'brand', 'gadget_type', 'age_years', 'usage_months', 'condition',
    'ram_gb', 'storage_gb', 'processor', 'battery_health', 'original_price', 'resale_price'
])
df.to_csv('gadget_resale_dataset.csv', index=False)
print(f"Dataset created: {len(df)} rows")
print(df.head())
