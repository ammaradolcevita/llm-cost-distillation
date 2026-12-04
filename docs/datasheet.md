# Datasheet: synthetic personal-finance ledgers

A short, honest description of the data this project evaluates models on, following
the idea of *Datasheets for Datasets* (Gebru et al., 2018): why it exists, what is in
it, how it was made, and where it falls short.

## Why it exists

The project asks whether a small open-weight model can do the job of Claude inside a
personal finance agent: answer money questions by writing SQL over the user's ledger.
Real ledgers are private, so the evaluation runs on **synthetic ledgers** that copy the
real agent's database structure and the way a real person records spending. No real
transactions are used anywhere.

## What is in it

Six made-up people living in five EU countries, 13 months each
(1 Nov 2025 – 30 Nov 2026), one DuckDB file per person.

| Person | City | Split | Transactions | Receipt items | Notable |
|---|---|---|---|---|---|
| Lena | Utrecht (NL) | train | 649 | 1,044 | weekly market, Valencia trip, new laptop |
| Jonas | Berlin (DE) | train | 611 | 1,082 | eats out a lot, Lisbon + Munich trips, refunded headphones |
| Sofia | Valencia (ES) | train | 821 | 1,106 | many small grocery visits, market meat and fish |
| Pieter | Ghent (BE) | train | 476 | 1,115 | car (fuel, service), big weekly shops, Provence road trip |
| Marta | Lisbon (PT) | test | 691 | 936 | freelancer (irregular income), vegetarian |
| Tom | Amsterdam (NL) | test | 768 | 668 | takeaway and taxis, fewer saved receipts |

*Counts with seed 42; regenerate with `uv run distill make-ledgers`.*

**What a model sees:** five views with exactly the columns of the real agent's views:
`v_spending`, `v_income`, `v_items`, `v_accounts`, `v_categories`. Spending has merchants,
two-level categories, free-text notes ("taxi home after the late train") and tags
(`trip-valencia`). Supermarket purchases have itemised receipt lines with till names
("LU PRINCE 300G"), short product types ("biscuits"), quantities, discounts and bottle
deposits.

**What a model never sees (hidden labels):** the food group of every receipt line
(sweets, meat, dairy…), the group of market purchases that only have a note
("ribeye steak" → meat), which transactions belong to which trip, and which purchase a
refund belongs to. They are stored in internal tables that the SQL sandbox blocks, and
are used only by code to compute right answers.

## How it was made

**Rule-based simulation, not an AI.** Each person is a set of settings
(`src/distill/data/people.py`): salary and pay day, rent and bills, favourite shops,
habits (how often and how much), trips and one-off events. One generator
(`src/distill/data/ledger.py`) applies the same rules to everyone, with a seeded random
number generator, so every run produces identical data on every machine.

| Rule | Example |
|---|---|
| Income | salary on pay day (Friday before if a weekend); Dutch/Belgian holiday allowance in May; freelance payments at random |
| Bills | rent on the 1st; energy bills ~25–40% higher Nov–Mar |
| Habits | coffee, restaurants, taxis, clothes N times a month; more in summer or December; some clothes returned (refund) |
| Groceries | 1–5 visits a week, often 2–3 shops on one day; itemised receipts; ~15% without saved items; prices rise ~3% a year |
| Market | weekly cash purchases with a two-word note, no items |
| Trips | flight ~6 weeks before, hotel, airport taxi, meals; no home groceries while away |

Why not let a language model write the ledgers: right answers must be exact to the
cent, the data must be reproducible, and no model in the comparison should have written
the data it is tested on.

**Style** (many small grocery visits, multi-shop days, short market notes, discounts,
mixed baskets, short "why" notes) follows the recording habits of the real agent's user.
Only these abstract rules were taken; no real record is stored anywhere.

## Calibration

Spending amounts were tuned against public statistics and are checked by a test
(`uv run distill check-calibration`):

- **Source:** Eurostat, Household Budget Survey 2020, *Structure of consumption
  expenditure by COICOP consumption purpose*
  ([HBS_STR_T211](https://ec.europa.eu/eurostat/databrowser/view/HBS_STR_T211/default/table)),
  per mille, for NL, DE, ES, BE and PT (`configs/calibration.yaml`).
- **Check 1 (mix):** for each COICOP group (food at home, clothing, household goods,
  health, transport, communications + recreation, restaurants and hotels), a person's
  share of non-housing spending must be between 1/3x and 3x their country's share.
  Housing is left out of the mix because Eurostat's housing share includes owners'
  imputed rent.
- **Check 2 (housing):** rent + energy is at least the national housing share
  (all our people rent in cities).
- **Before tuning,** eating out was up to 3.6x the national share and household goods
  as low as 0x; after tuning every group is between 0.4x and 2.9x.

## Train / test split

Split **by person**, never by question: questions for training come only from the four
train people; the frozen test set comes only from Marta and Tom. Test people also use
different category names ("Supermarket" instead of "Groceries") and account names
("Everyday account" instead of "Main account"), so memorising the training people does
not help.

## Known limits

- **Six people** are a small, hand-designed population: all single, all renting, all in
  cities, ages roughly 25–40. No families, owners, students or retirees.
- **Calibrated on mix, not on levels.** Shares match Eurostat within a wide band; the
  absolute amounts (salaries, rents) are plausible but not drawn from a cited
  distribution.
- **Eurostat's 2020 survey** reflects the pandemic year (less eating out and travel than
  usual), and covers all households, not young single renters.
- **No transfers, savings, loans or crypto,** although the real agent supports them; the
  views that need them (`v_movements`, `v_account_balances`) are left out.
- **All text is English** (notes, item names), on purpose: the test is about turning a
  question into correct SQL, not about language.
- **Real chain and brand names** (Albert Heijn, Milka) appear for realism; all people,
  employers, landlords, cafes and restaurants are made up.
- **Times of day** are not simulated: every transaction is at 12:00, as the real agent
  stores a date without a time.

## Use and distribution

Made for evaluating and fine-tuning models on this one task. The generated `.duckdb`
files are not committed; the code and seed are the dataset. MIT license, like the repo.
