# Bring your shop to Mini-kit

Mini-kit answers your customers from **your** help centre and **your** orders. This guide takes
you from your own data to a working assistant: fill in three files, run one check, load.

## Privacy first

- **Mini-kit never needs personal data.** No names, e-mail addresses, phone numbers or street
  addresses: an order id, a customer id (any internal number), the postcode and the city are
  enough. The checker **refuses** files with such columns or with e-mail addresses in them.
- **Try it with sample or anonymised data.** Replace customer ids with made-up ones if you like;
  they only need to be consistent between orders of the same customer.
- **Real customer data only on your own server.** Mini-kit is self-hosted: it runs on your
  machine or your cloud account, and nothing leaves it. Never upload real customer data to the
  public demo.

## What you need

A folder with these files (copy `onboarding/templates/` and fill it in):

```
my-shop/
├── shop.toml          your shop's settings
├── orders.csv         one row per order
├── order_items.csv    one row per product line in an order
├── payments.csv       optional: one row per payment
└── help-center/       your help-centre articles, one .md file each
```

CSV files: UTF-8 ("CSV UTF-8" in Excel or Google Sheets), comma-separated, the column names
exactly as below in the first row. Dates as `YYYY-MM-DD` or `YYYY-MM-DD HH:MM`. Amounts as plain
numbers with a dot (`24.90`, no currency sign), in the currency named in `shop.toml`.

### shop.toml

Your shop's name, country, currency, languages, time zone, return window and support hours. See
the commented template; every field is explained there.

### orders.csv

| Column | Required | Meaning |
|---|---|---|
| `order_id` | yes | Your order number. At least 8 letters/digits (`MS-260001`): customers type it, with their postcode, to open their order in the chat |
| `customer_id` | yes | Any internal id of the customer, the same for all their orders |
| `status` | yes | One of `placed`, `paid`, `preparing`, `shipped`, `delivered`, `canceled` |
| `ordered_at` | yes | When the order was placed |
| `paid_at`, `shipped_at`, `delivered_at` | if known | When it was paid, handed to the carrier, delivered |
| `estimated_delivery` | recommended | The delivery date you promised; lateness is computed from it |
| `postcode` | yes | The delivery postcode; the second half of the customer's "key" to their order |
| `city`, `region`, `country` | optional | Delivery city, region, 2-letter country code |

### order_items.csv

| Column | Required | Meaning |
|---|---|---|
| `order_id` | yes | Must exist in `orders.csv` |
| `line` | yes | 1, 2, 3 … within the order |
| `product_id`, `product_name` | yes | Your SKU and the name customers know |
| `category` | optional | Helps answers like "the lamp in your order" |
| `quantity` | optional | Default 1 |
| `unit_price` | yes | Price of one unit |
| `shipping_cost` | optional | Shipping charged for this line |

### payments.csv (optional)

`order_id`, `method` (`card`, `paypal`, `mbway`, `transfer` …), `amount`, `installments`
(optional). If present, the checker compares each order's payments with its items + shipping.

### help-center/

One Markdown file per article, with a short header:

```markdown
---
id: returns
title: How do I return an item?
---
You can return any item within 14 days of delivery ...

## How to start a return
...
```

`id`: lowercase-with-dashes, unique. Sections start with `## `; the assistant cites articles by
id and can link one article from another with `[kb:refunds]`. Converting a PDF or a web page:
paste its text into such a file, one article per topic.

## Steps

```bash
uv run python scripts/onboard.py check my-shop/           # 1. validate, nothing is written
uv run python scripts/onboard.py load  my-shop/           # 2. load into its own database area
uv run --extra rag python scripts/onboard.py index my-shop/   # 3. index the help centre
echo "SHOP=my-shop" >> .env                               # 4. point the assistant at it
```

1. **check** lists every problem with its file and row: a missing column, an unknown status, a
   date it can't read, an item for an order that doesn't exist, payments that don't add up, two
   orders whose chat codes would collide, a link to an article that doesn't exist. **Errors**
   must be fixed before loading; **warnings** are worth a look but don't block. Run it until it
   says `OK, ready to load`.
2. **load** creates the database area `shop_<slug>` (for example `shop_my_shop`) with your data.
   Run it again with `--replace` after changing the files.
3. **index** makes your help centre searchable. Run it again after editing articles.
4. With `SHOP=<slug>` the assistant reads only your shop. Remove the line to go back to the
   demo shop.

## What stays the same

The assistant reads your shop through the same safeguards as the demo: a **read-only** database
role, **fixed** queries (the model never writes SQL), a customer sees **only their own** orders
(by order code + postcode), and every answer has to be grounded in your orders or a help-centre
article.

## Current limits (December 2026)

- The assistant's instructions still describe the demo's Brazilian marketplace, and the return
  window in its date maths is the demo's 7 days. Next step: read both from `shop.toml`.
- Your own eval (the assistant's score on your data, before and after a short fine-tune) is the
  next command, `onboard.py eval`.
- Uploading through a web page in the admin area comes later; it will use the same checker.
