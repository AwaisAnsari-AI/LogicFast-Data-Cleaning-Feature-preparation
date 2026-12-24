# Data Preparation Log

Task: predict whether an order is large (quantity x unit price above $100).

| Step | Rows affected | Rows left | Reason |
|---|---|---|---|
| Load shop_orders.csv | 0 | 220 | Raw data, original file is not changed |
| Standardise city | 6 | 220 | Same value, different spelling |
| Standardise product | 2 | 220 | Same value, different spelling |
| Standardise payment_method | 3 | 220 | Same value, different spelling |
| Remove duplicates | 5 | 215 | A copy would count one order twice |
| Missing unit_price_usd found | 5 | 215 | Blank in raw data, row dropped later |
| Invalid unit_price_usd set to missing | 3 | 215 | Price must be above 0 and at most $500 |
| Invalid quantity set to missing | 3 | 215 | Quantity must be at least 1 |
| Invalid customer_rating set to missing | 1 | 215 | Rating must be 1 to 5 |
| Missing city set to Unknown | 6 | 215 | Cannot be guessed |
| Missing payment_method set to Unknown | 3 | 215 | Cannot be guessed |
| Missing customer_rating kept | 13 | 215 | Not used as a feature |
| Drop rows without price or quantity | 11 | 204 | Target cannot be calculated |
| Create target is_large | 204 | 204 | Order value above $100 |
| Split: training set | 163 | 204 | 80%, random_state=42, stratified on is_large |
| Split: test set | 41 | 204 | 20%, held out |
| One-hot encode categories | 204 | 204 | 1/2/3 would invent an order between cities or products |
| Scale unit_price_usd | 204 | 204 | Mean and std taken from training data only |

## Split check

| Set | Rows | Large orders | Large share |
|---|---|---|---|
| Train | 163 | 71 | 43.6% |
| Test | 41 | 18 | 43.9% |

## Features and target

- X: product, city, payment_method, unit_price_usd
- y: is_large
- Left out: quantity (leaks the target), customer_rating (known after the order), order_id and order_date (not used in this first version)

## Notes

- Cleaning rules are fixed values; no median or average is taken from the data.
- Unusual but possible values (quantity 50, a $70.23 mouse) were kept.
- To repeat: pip install -r requirements.txt, then python prepare_data.py
