# Conventions

Every model gets this page word for word, together with the schema card and today's
date. The right answers are computed by code using exactly these rules, so a question
has one right answer, not several defensible ones.

## Dates and periods

"Today" is the date given in the context. Weeks start on Monday. All periods include
their first and last day.

| The question says | It means |
|---|---|
| today / yesterday | that one day |
| this week | Monday of this week up to today |
| last week | Monday to Sunday of the previous week |
| this month | the 1st of this month up to today |
| last month | the whole previous calendar month |
| in March (a month name) | the most recent March that has started; if today is in March, March 1 up to today |
| this year | January 1 up to today |
| last year | the whole previous calendar year |
| the last 7 days / the last 30 days | today and the 6 (or 29) days before it |
| this summer | June 1 to August 31 of this year, up to today; if today is before June 1, last year's summer |
| since a date | that date up to today |

## Money

- Spending comes from `v_spending.amount_eur`. Refunds are already negative there, so
  a total is **net of refunds**.
- Income comes from `v_income.amount_eur`.
- All amounts are euros, rounded to the cent (half up). Give money as a plain number,
  for example `35.9` or `35.90`, not `"€35,90"`.
- If nothing matches, the answer is `0` (money) or `0` (count), not "no data".

## Categories, merchants, items

- A category question includes its sub-categories: use `top_category` when the
  category has children (see `v_categories.parent`).
- "How many times" / "how many purchases" counts transactions (rows), not items.
- An item group ("sweets", "meat", "dairy") means the receipt items of that kind in
  `v_items`, by price after discount (`price_eur`), **plus** purchases without a
  receipt whose note says they were that kind (for example a market purchase with the
  note "ribeye steak" counts as meat).
- Receipt lines with `item_type` `deposit` (bottle deposit) or `bag` belong to no item
  group, but they are part of the purchase total.
- Names (merchant, category) are given exactly as they appear in the data.

## Averages and comparisons

- "Average per month" = the total over the whole calendar months in the period
  divided by the number of those months, **including months with nothing spent**.
  The current, unfinished month is left out unless the question names it.
- "Biggest" / "most expensive" = the single largest `amount_eur`.
- "Top category" = the category with the largest total in the period.
- A comparison ("more in March or April?") answers with the name of the bigger one
  as text, and gives both totals in the explanation.

## The answer format

Reply with one JSON object:

```json
{"type": "money", "values": [35.90], "explanation": "You spent €35.90 on groceries in March: Albert Heijn €23.41 and Jumbo €12.49."}
```

| type | values holds | example |
|---|---|---|
| `money` | numbers in euros | `[35.90]` |
| `count` | whole numbers | `[11]` |
| `date` | dates as `YYYY-MM-DD` | `["2026-03-15"]` |
| `text` | names or short words | `["Albert Heijn"]` |

Usually `values` has one entry. When the question asks for several things (for
example "my top 3 categories"), give them all; order does not matter. Every number in
the explanation must come from the data you fetched.
