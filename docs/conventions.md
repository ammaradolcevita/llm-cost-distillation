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
| the last 3 / 6 / 12 months | the 3 (6, 12) whole calendar months before this month |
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
- "How many times" / "how many purchases" counts purchases (rows of `v_spending` with
  a positive amount), not items. Refunds are not purchases.
- "When did I last pay / buy at X" = the date of the most recent purchase there.
- Names (merchant, category) are given exactly as they appear in the data.

## Item groups

An item group ("sweets", "meat") means the receipt lines of that kind in `v_items`, by
price after discount (`price_eur`), **plus** grocery purchases (the groceries category,
whatever its name in your data) that have no receipt lines and whose note says they
were that kind: a market purchase with the note "ribeye steak" counts as meat. Gifts,
cafes and restaurants never count toward an item group, whatever their note says. The data has no group column: decide from `item_type`, `name_clean` and
`name_raw`, using these definitions.

| Group | What belongs to it |
|---|---|
| dairy | milk, yoghurt, cheese, butter, eggs, plant drinks (oat drink), chocolate milk |
| meat | chicken, beef, pork, bacon, sausages, ham |
| fish | fish and seafood, also canned tuna |
| fruit and vegetables | fresh fruit and vegetables (frozen ones are "frozen") |
| bakery | bread, baguettes, croissants |
| sweets | chocolate, candy, biscuits, cookies, ice cream, sweet pastries (stroopwafels, pasteis de nata) |
| snacks | crisps, nuts |
| drinks | water, juice, soft drinks (non-alcoholic) |
| alcohol | beer, wine |
| pantry | pasta, rice, sauces, oil, oats, coffee beans, spreads, olives |
| frozen | frozen meals and vegetables |
| household | cleaning products, toilet paper, kitchen roll |
| personal care | toothpaste, shampoo |

Receipt lines with `item_type` `deposit` (bottle deposit) or `bag` belong to no group,
but they are part of the purchase total. Flowers belong to no group.

## Trips

- A trip with a tag (`tags` contains `trip-valencia`) costs everything with that tag,
  including the flight booked weeks before.
- A day out without a tag ("my day in The Hague") costs everything spent on that day.

## Averages and comparisons

- "Average per month" = the total over the whole calendar months in the period
  divided by the number of those months, **including months with nothing spent**.
  The current, unfinished month is left out unless the question names it.
- "Biggest" / "most expensive" = the single largest `amount_eur`.
- "Which category did I spend the most on" compares the categories as stored
  (`category`, not `top_category`) and gives the one with the largest total in the
  period; "apart from rent" leaves the rent category out.
- A comparison ("more in March or April?") answers with the name of the bigger one
  as text, and gives both totals in the explanation.
- "Has it gone up compared with ...?" compares the two totals and answers `yes` or
  `no` as text.
- "Average per week" = the total divided by (the number of days in the period ÷ 7),
  rounded to the cent.
- "Which month was the most expensive" answers with the month and year as text, for
  example `June 2026`.
- **Fixed monthly bills** = payees with exactly one payment in every calendar month of
  the data so far (rent, energy, phone, subscriptions, gym, a monthly pass).
- "How much of a salary was left when the next one came" = that salary minus all
  spending from the day it arrived up to the day before the next salary arrived (it
  can be negative).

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
| `table` | rows of `[label, number]` | `[["2026-10", 12.40], ["2026-11", 0]]` |

A **per-month table** has one row per calendar month, labelled `YYYY-MM`, including
months with nothing spent (`0`). Without a period, it covers every month of the data
up to this month. Every row must be right.

Usually `values` has one entry. When the question asks for several things (for
example "my top 3 categories"), give them all; order does not matter. Every number in
the explanation must come from the data you fetched.

## Recording a transaction (RECORD)

A chat message such as *"Paid 12.40 at Bolt yesterday"* becomes one transaction:

```json
{"action": "record", "transaction": {"type": "expense", "amount_eur": 12.40,
 "date": "2026-11-18", "account": "Everyday account", "category": "Taxis & rides",
 "merchant": "Bolt", "note": null}}
```

- **type:** `expense` (a purchase), `refund` (money back from a shop), `income`
  (money in), `transfer` (between the user's own accounts).
- **amount_eur:** euros, positive (the type gives the direction).
- **date:** no date in the message means today. "On Saturday" (a weekday name) means
  the most recent such day before today. "On 3 November" means the most recent
  3 November up to today.
- **account:** an account name from the context. No account in the message means the
  default account. A refund goes back to the account the purchase was paid from.
- **category:** a category name from the context, as specific as possible (the
  category, not its parent); for a merchant the user has used before, the same
  category as before. Required for expenses and refunds.
- **merchant:** the shop or payer as the user wrote it. **note:** why, if the user
  says why ("late from the client office"); otherwise null.
- **Cash from an ATM** is a `transfer` from the default account (`account`) to the cash
  account (`to_account`), with no category.
- **Foreign money:** `units` is the amount paid and `unit` its currency code (GBP,
  USD, CHF); `amount_eur` is what the bank charged in euros.

**When to ask instead.** Never invent a fact you cannot know. Reply

```json
{"action": "ask", "missing": "amount", "question": "How much was it?"}
```

when the message has no amount (`"missing": "amount"`), or when it was paid in a
foreign currency and the euro amount is not given (`"missing": "eur_amount"`).
