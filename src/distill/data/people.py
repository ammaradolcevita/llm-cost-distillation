"""The six fake people, written as settings (not as text for an AI).

A `Person` is a bag of numbers and lists: salary, rent, which shops, how often they
eat out, which trips they take. The ledger generator (`ledger.py`) reads these
settings and rolls seeded dice to turn them into a year of transactions. Same rules
for everyone; different settings give each person a different life.

4 people are for training, 2 for the frozen test set. The test people use a
different set of category and account names, so a model cannot just memorise ours.

All people, employers, cafes and restaurants are made up. Supermarket chains are real
names, used only as realistic flavour. Amounts are placeholders until step 4c
calibrates them against public statistics.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

Range = tuple[float, float]  # (lowest, highest); the dice pick a value in between
AccountRole = Literal["main", "credit", "cash"]

# ---------- categories: one fixed tree, two sets of display names ----------

# key -> parent key (None = top level). Expense categories.
EXPENSE_TREE: dict[str, str | None] = {
    "food": None,
    "groceries": "food",
    "eating_out": "food",
    "coffee": "food",
    "home": None,
    "rent": "home",
    "utilities": "home",
    "household": "home",
    "transport": None,
    "public_transport": "transport",
    "taxi": "transport",
    "car": "transport",
    "health": None,
    "shopping": None,
    "clothes": "shopping",
    "electronics": "shopping",
    "gifts": "shopping",
    "leisure": None,
    "sport": "leisure",
    "entertainment": "leisure",
    "subscriptions": "leisure",
    "travel": None,
    "flights": "travel",
    "hotels": "travel",
    "other": None,
}
INCOME_CATEGORIES: tuple[str, ...] = ("salary", "freelance", "other_income")

# Shown in v_categories.description (Finance Agent lets Claude read what a category is for).
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "food": "everything to eat and drink", "groceries": "supermarkets and markets",
    "eating_out": "restaurants, takeaway, bars", "coffee": "coffee and snacks on the go",
    "home": "the place I live", "rent": "monthly rent", "utilities": "energy and water",
    "household": "things for the home", "transport": "getting around",
    "public_transport": "trains, trams, buses, bike share", "taxi": "taxis and ride apps",
    "car": "fuel, parking, insurance, repairs, rentals", "health": "pharmacy, doctor, dentist",
    "shopping": "things I buy", "clothes": "clothes and shoes",
    "electronics": "devices and accessories", "gifts": "presents for others",
    "leisure": "free time", "sport": "gym, climbing, swimming",
    "entertainment": "cinema, concerts, events", "subscriptions": "streaming, phone, internet",
    "travel": "trips away from home", "flights": "plane tickets", "hotels": "places to stay",
    "other": "anything else", "salary": "monthly pay", "freelance": "paid side work",
    "other_income": "refunds from the tax office, things I sold",
}  # fmt: skip

# Train people see set A; test people see set B (same meaning, different words).
NAME_SETS: dict[str, dict[str, str]] = {
    "A": {
        "food": "Food", "groceries": "Groceries", "eating_out": "Eating out",
        "coffee": "Coffee", "home": "Home", "rent": "Rent", "utilities": "Utilities",
        "household": "Household", "transport": "Transport",
        "public_transport": "Public transport", "taxi": "Taxi", "car": "Car",
        "health": "Health", "shopping": "Shopping", "clothes": "Clothes",
        "electronics": "Electronics", "gifts": "Gifts", "leisure": "Leisure",
        "sport": "Sport", "entertainment": "Entertainment",
        "subscriptions": "Subscriptions", "travel": "Travel", "flights": "Flights",
        "hotels": "Hotels", "other": "Other", "salary": "Salary",
        "freelance": "Freelance", "other_income": "Other income",
    },
    "B": {
        "food": "Food & drink", "groceries": "Supermarket", "eating_out": "Restaurants",
        "coffee": "Cafes", "home": "Living", "rent": "Housing rent",
        "utilities": "Energy & water", "household": "Home supplies",
        "transport": "Getting around", "public_transport": "Public transit",
        "taxi": "Taxis & rides", "car": "Car costs", "health": "Health & care",
        "shopping": "Personal shopping", "clothes": "Clothing", "electronics": "Gadgets",
        "gifts": "Presents", "leisure": "Free time", "sport": "Sports",
        "entertainment": "Going out", "subscriptions": "Streaming & apps",
        "travel": "Holidays", "flights": "Air travel", "hotels": "Accommodation",
        "other": "Misc", "salary": "Wages", "freelance": "Side jobs",
        "other_income": "Extra income",
    },
}  # fmt: skip


# ---------- building blocks of a person ----------


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Account(_Strict):
    name: str
    kind: Literal["checking", "credit_card", "cash"]
    description: str


class Bill(_Strict):
    """A fixed monthly payment: rent, energy, phone, streaming."""

    category: str
    merchant: str
    day: int  # day of the month it is paid
    amount: float
    vary: float = 0.0  # +/- this fraction each month (energy bills move, rent does not)
    winter_extra: float = 0.0  # extra fraction from November to March (heating)
    account: AccountRole = "main"
    note: str | None = None


class Habit(_Strict):
    """Something that happens a few times a month at random days: coffee, taxi, dinner."""

    category: str
    merchants: tuple[str, ...]
    per_month: tuple[int, int]
    amount: Range
    account: AccountRole = "main"
    notes: tuple[str, ...] = ()  # short "why" stories; one may be attached
    note_chance: float = 0.0
    summer: float = 1.0  # multiplier on how often, June to August
    december: float = 1.0  # multiplier in December (gifts, dinners)
    refund_chance: float = 0.0  # chance a purchase is later returned (shopping)


class Groceries(_Strict):
    shops: tuple[str, ...]  # first shop is the favourite
    visits_per_week: tuple[int, int]
    basket: tuple[int, int]  # how many lines on a normal receipt
    multi_shop_chance: float = 0.3  # chance a visit day also includes 1-2 other shops
    receipt_chance: float = 0.85  # chance the receipt items were saved
    avoid: tuple[str, ...] = ()  # item types this person never buys (vegetarian: meat, fish)
    account: AccountRole = "main"


class MarketBuy(_Strict):
    note: str  # very short, as people really write it: "veg", "cheese"
    group: str | None  # hidden true item group, for item-group questions ("meat")
    amount: Range


class Market(_Strict):
    """A weekly street market: paid cash, a two-word note, no receipt items."""

    name: str
    weekday: int  # 0 = Monday ... 5 = Saturday
    chance: float  # chance they go in a given week
    buys: tuple[MarketBuy, ...]


class Trip(_Strict):
    key: str  # hidden label: lets code find every transaction of this trip
    place: str
    start: date
    nights: int
    flight: tuple[str, Range] | None  # (airline, price); booked ~6 weeks before
    hotel: tuple[str, Range]  # (hotel, price per night); paid at check-in
    restaurants: tuple[str, ...]
    meals_per_day: tuple[int, int] = (1, 2)
    taxi: tuple[str, Range] | None = None  # airport taxi on arrival


class Spend(_Strict):
    category: str
    merchant: str
    amount: float
    note: str | None = None


class DayTrip(_Strict):
    """A day out in another city: no tag (people rarely tag a single day), short notes,
    and nothing else is spent that day. Hidden label `key` marks every purchase."""

    key: str
    place: str
    day: date
    spends: tuple[Spend, ...]


class Event(_Strict):
    """A one-off purchase on a known day (a new laptop, a dentist visit)."""

    day: date
    category: str
    merchant: str
    amount: float
    note: str | None = None
    account: AccountRole = "main"
    refund: float | None = None  # part of it refunded ~10 days later


class IncomeEvent(_Strict):
    day: date
    category: str
    source: str
    amount: float
    note: str | None = None


class Salary(_Strict):
    source: str
    amount: float
    day: int  # paid on this day, or the Friday before if it falls on a weekend
    holiday_allowance_month: int | None = None  # NL/BE: extra ~8% in May


class Person(_Strict):
    key: str
    name: str
    city: str
    split: Literal["train", "test"]
    names: Literal["A", "B"]  # which category name set this person's app uses
    accounts: dict[AccountRole, Account]
    salary: Salary | None
    bills: tuple[Bill, ...]
    groceries: Groceries
    market: Market | None = None
    habits: tuple[Habit, ...]
    income_habits: tuple[Habit, ...] = ()  # irregular income (freelance clients)
    trips: tuple[Trip, ...] = ()
    day_trips: tuple[DayTrip, ...] = ()
    events: tuple[Event, ...] = ()
    income_events: tuple[IncomeEvent, ...] = ()


def _accounts_a(bank: str) -> dict[AccountRole, Account]:
    return {
        "main": Account(name="Main account", kind="checking",
                        description=f"{bank} current account; salary in, bills and cards out"),
        "credit": Account(name="Credit card", kind="credit_card",
                          description="Visa; used for travel and online shopping"),
        "cash": Account(name="Cash", kind="cash", description="wallet cash; markets"),
    }  # fmt: skip


def _accounts_b(bank: str) -> dict[AccountRole, Account]:
    return {
        "main": Account(name="Everyday account", kind="checking",
                        description=f"{bank} debit account for daily spending"),
        "credit": Account(name="Visa card", kind="credit_card",
                          description="credit card for trips and big purchases"),
        "cash": Account(name="Wallet", kind="cash", description="cash in my wallet"),
    }  # fmt: skip


# ---------- the six people ----------

LENA = Person(
    key="lena", name="Lena", city="Utrecht", split="train", names="A",
    accounts=_accounts_a("Dutch bank"),
    salary=Salary(source="Studio Vierkant BV", amount=3420.0, day=25,
                  holiday_allowance_month=5),
    bills=(
        Bill(category="rent", merchant="Woonstede Verhuur", day=1, amount=1150.0),
        Bill(category="utilities", merchant="Groene Stroom Energie", day=5, amount=118.0,
             vary=0.05, winter_extra=0.35),
        Bill(category="utilities", merchant="Waterbedrijf Midden", day=12, amount=21.5),
        Bill(category="subscriptions", merchant="Spotify", day=9, amount=11.99,
             account="credit"),
        Bill(category="subscriptions", merchant="Belkans Mobiel", day=20, amount=17.5),
        Bill(category="sport", merchant="Klimhal Bouldergarage", day=3, amount=59.0),
        Bill(category="public_transport", merchant="Swapfiets", day=6, amount=19.9,
             note="bike subscription"),
    ),
    groceries=Groceries(shops=("Albert Heijn", "Jumbo", "Lidl"), visits_per_week=(2, 4),
                        basket=(3, 9)),
    market=Market(name="Vredenburg market", weekday=5, chance=0.55, buys=(
        MarketBuy(note="veg", group="fruit_veg", amount=(6, 14)),
        MarketBuy(note="cheese", group="dairy", amount=(7, 16)),
        MarketBuy(note="fish", group="fish", amount=(9, 18)),
        MarketBuy(note="flowers", group=None, amount=(5, 12)),
        MarketBuy(note="stroopwafels", group="sweets", amount=(3, 5)),
    )),
    habits=(
        Habit(category="coffee", merchants=("Koffie Klub", "Bakkerij Lotje"),
              per_month=(3, 7), amount=(3.2, 6.8)),
        Habit(category="eating_out", merchants=("Trattoria Sole", "Pho Ninh", "Cafe de Bocht",
                                               "Thai Orchid Utrecht"),
              per_month=(2, 5), amount=(18, 62), december=1.6,
              notes=("dinner with Eva", "team dinner", "birthday dinner for Sanne",
                     "lunch after the museum"), note_chance=0.4),
        Habit(category="public_transport", merchants=("NS",), per_month=(3, 6),
              amount=(4.6, 24.0), notes=("train to Amsterdam", "train to my parents"),
              note_chance=0.5),
        Habit(category="taxi", merchants=("Uber",), per_month=(0, 1), amount=(14, 32),
              notes=("taxi home after the late train", "rain, taxi to the station"),
              note_chance=0.9),
        Habit(category="clothes", merchants=("Zalando", "COS", "Uniqlo"), per_month=(0, 2),
              amount=(25, 120), account="credit", refund_chance=0.2),
        Habit(category="household", merchants=("HEMA", "Action"), per_month=(1, 2),
              amount=(4, 30)),
        Habit(category="health", merchants=("Etos", "Apotheek Lombok"), per_month=(0, 2),
              amount=(4, 25)),
        Habit(category="entertainment", merchants=("Pathe Utrecht", "TivoliVredenburg",
                                                   "Centraal Museum"),
              per_month=(1, 3), amount=(12, 45)),
        Habit(category="gifts", merchants=("Bol.com", "Boekhandel Broese"), per_month=(0, 1),
              amount=(15, 60), december=3.0,
              notes=("birthday gift for Sanne", "gift for mum", "Sinterklaas gift"),
              note_chance=0.7),
    ),
    trips=(
        Trip(key="valencia-2026-05", place="Valencia", start=date(2026, 5, 14), nights=4,
             flight=("Transavia", (120, 190)), hotel=("Hotel Mar Azul Valencia", (85, 110)),
             restaurants=("La Pepica Playa", "Bar Ruzafa", "Horchateria Santa Catalina"),
             taxi=("Taxi Valencia", (24, 32))),
    ),
    events=(
        Event(day=date(2026, 2, 10), category="electronics", merchant="Coolblue",
              amount=1249.0, note="new laptop, the old one died", account="credit"),
        Event(day=date(2026, 3, 18), category="health", merchant="Tandartspraktijk Oost",
              amount=86.4, note="dentist check-up and cleaning"),
        Event(day=date(2026, 9, 6), category="sport", merchant="Bever", amount=139.95,
              note="new climbing shoes", account="credit", refund=None),
    ),
    income_events=(
        IncomeEvent(day=date(2026, 6, 2), category="other_income",
                    source="Belastingdienst", amount=412.0, note="tax refund 2025"),
        IncomeEvent(day=date(2026, 4, 11), category="other_income", source="Marktplaats",
                    amount=180.0, note="sold my old bike"),
    ),
    day_trips=(
        DayTrip(key="the-hague-2026-08-29", place="The Hague", day=date(2026, 8, 29), spends=(
            Spend(category="public_transport", merchant="NS", amount=23.4,
                  note="train to The Hague and back"),
            Spend(category="coffee", merchant="Kiosk Den Haag Centraal", amount=2.6,
                  note="water at the station"),
            Spend(category="entertainment", merchant="Mauritshuis", amount=21.5,
                  note="Girl with a Pearl Earring, finally"),
            Spend(category="eating_out", merchant="Lunchroom Het Plein", amount=17.8),
            Spend(category="gifts", merchant="Museumshop Mauritshuis", amount=12.95,
                  note="postcards and a magnet for mum"),
        )),
    ),
)  # fmt: skip

JONAS = Person(
    key="jonas", name="Jonas", city="Berlin", split="train", names="A",
    accounts=_accounts_a("German bank"),
    salary=Salary(source="Nordlicht Software GmbH", amount=4180.0, day=28),
    bills=(
        Bill(category="rent", merchant="Kreuzberg Wohnen GmbH", day=1, amount=1340.0),
        Bill(category="utilities", merchant="Spreestrom", day=15, amount=74.0, vary=0.04,
             winter_extra=0.25),
        Bill(category="public_transport", merchant="BVG", day=1, amount=58.0,
             note="Deutschlandticket"),
        Bill(category="sport", merchant="Urban Gym Berlin", day=4, amount=34.9),
        Bill(category="subscriptions", merchant="Netflix", day=17, amount=13.99,
             account="credit"),
        Bill(category="subscriptions", merchant="Funkwelle Mobilfunk", day=22, amount=14.99),
    ),
    groceries=Groceries(shops=("REWE", "Aldi", "Edeka"), visits_per_week=(2, 3),
                        basket=(4, 12), multi_shop_chance=0.2),
    habits=(
        Habit(category="coffee", merchants=("Kaffeebar Oranien", "Baeckerei Kraus"),
              per_month=(6, 12), amount=(2.8, 5.9)),
        Habit(category="eating_out", merchants=("Burgerei Kreuzberg", "Sushi Hanami",
                                               "Doener Eck", "Pizzeria Vesuvio Berlin"),
              per_month=(4, 8), amount=(9, 48), summer=1.3, december=1.4,
              notes=("lunch with the team", "date night", "Friday drinks and food"),
              note_chance=0.3),
        Habit(category="taxi", merchants=("Bolt", "Uber"), per_month=(1, 3), amount=(11, 28),
              notes=("late night home from Friedrichshain", "taxi to the airport BER"),
              note_chance=0.6),
        Habit(category="clothes", merchants=("Zalando", "Uniqlo", "COS"), per_month=(1, 2),
              amount=(30, 140), account="credit", refund_chance=0.3),
        Habit(category="electronics", merchants=("MediaMarkt", "Amazon"), per_month=(0, 1),
              amount=(15, 90), account="credit"),
        Habit(category="entertainment", merchants=("Berghain", "Astra Kulturhaus", "Yorck Kino"),
              per_month=(1, 3), amount=(12, 35), summer=1.4),
        Habit(category="health", merchants=("dm", "Apotheke am Markt"), per_month=(1, 2),
              amount=(5, 30)),
        Habit(category="household", merchants=("IKEA Lichtenberg", "Hornbach"),
              per_month=(0, 2), amount=(8, 70)),
        Habit(category="public_transport", merchants=("Deutsche Bahn", "FlixBus"),
              per_month=(0, 2), amount=(20, 80),
              notes=("train to Hamburg", "visiting my parents in Leipzig"), note_chance=0.7),
    ),
    trips=(
        Trip(key="lisbon-2026-09", place="Lisbon", start=date(2026, 9, 18), nights=5,
             flight=("easyJet", (95, 170)), hotel=("Casa Alfama Guesthouse", (90, 125)),
             restaurants=("Taberna do Largo", "Pastelaria Belem Doce", "Cervejaria Rio"),
             meals_per_day=(2, 3), taxi=("Taxi Lisboa", (16, 22))),
        Trip(key="munich-2025-12", place="Munich", start=date(2025, 12, 23), nights=3,
             flight=None, hotel=("Pension Isartor", (70, 85)),
             restaurants=("Gasthaus Augustiner Hof",)),
    ),
    events=(
        Event(day=date(2025, 11, 20), category="public_transport", merchant="Deutsche Bahn",
              amount=79.9, note="ICE ticket to Munich for Christmas"),
        Event(day=date(2026, 7, 3), category="electronics", merchant="MediaMarkt",
              amount=349.0, note="noise cancelling headphones", account="credit",
              refund=349.0),
        Event(day=date(2026, 2, 16), category="health", merchant="Physio Kreuzberg",
              amount=180.0, note="physio for my back, 6 sessions"),
    ),
    day_trips=(
        DayTrip(key="potsdam-2026-06-13", place="Potsdam", day=date(2026, 6, 13), spends=(
            Spend(category="public_transport", merchant="BVG", amount=4.4,
                  note="zone C extension to Potsdam"),
            Spend(category="entertainment", merchant="Schloss Sanssouci", amount=22.0,
                  note="palace tickets"),
            Spend(category="eating_out", merchant="Biergarten am Neuen Garten", amount=19.6,
                  note="lunch in Potsdam"),
            Spend(category="coffee", merchant="Eis Cafe Brandenburger Strasse", amount=4.8),
        )),
    ),
)  # fmt: skip

SOFIA = Person(
    key="sofia", name="Sofia", city="Valencia", split="train", names="A",
    accounts=_accounts_a("Spanish bank"),
    salary=Salary(source="Colegio Turia", amount=2280.0, day=30),
    bills=(
        Bill(category="rent", merchant="Inmobiliaria Benimaclet", day=1, amount=820.0),
        Bill(category="utilities", merchant="Luz Levante", day=8, amount=62.0, vary=0.15),
        Bill(category="utilities", merchant="Aguas de Valencia", day=20, amount=28.0,
             vary=0.1),
        Bill(category="subscriptions", merchant="Movistar Fibra", day=3, amount=39.9),
        Bill(category="sport", merchant="Piscina Municipal Benimaclet", day=5, amount=27.0),
    ),
    groceries=Groceries(shops=("Mercadona", "Consum", "Lidl"), visits_per_week=(3, 5),
                        basket=(2, 7), multi_shop_chance=0.35),
    market=Market(name="Mercado Central", weekday=5, chance=0.7, buys=(
        MarketBuy(note="fruit", group="fruit_veg", amount=(5, 12)),
        MarketBuy(note="ribeye steak", group="meat", amount=(12, 24)),
        MarketBuy(note="jamon", group="meat", amount=(8, 20)),
        MarketBuy(note="fish for paella", group="fish", amount=(10, 22)),
        MarketBuy(note="olives", group="pantry", amount=(3, 6)),
    )),
    habits=(
        Habit(category="coffee", merchants=("Cafe Ruzafa", "Horno San Bruno"),
              per_month=(5, 10), amount=(1.4, 3.8)),
        Habit(category="eating_out", merchants=("Casa Montana", "Bodega La Pascuala",
                                               "Tapas El Tossal"),
              per_month=(2, 5), amount=(12, 45), summer=1.5,
              notes=("tapas with Lucia", "Sunday paella with family", "school colleagues dinner"),
              note_chance=0.4),
        Habit(category="public_transport", merchants=("Metrovalencia", "Valenbisi"),
              per_month=(2, 6), amount=(1.6, 10.0)),
        Habit(category="clothes", merchants=("Zara", "Mango", "Primark"), per_month=(1, 2),
              amount=(15, 70), refund_chance=0.25),
        Habit(category="health", merchants=("Farmacia Aragon",), per_month=(1, 3),
              amount=(5, 30)),
        Habit(category="household", merchants=("IKEA Alfafar", "Leroy Merlin"),
              per_month=(0, 2), amount=(6, 60)),
        Habit(category="public_transport", merchants=("Renfe", "BlaBlaCar"), per_month=(0, 2),
              amount=(12, 45), notes=("train to Madrid to see my sister",), note_chance=0.6),
        Habit(category="gifts", merchants=("El Corte Ingles", "Fnac"), per_month=(0, 1),
              amount=(20, 60), december=3.0, notes=("gift for my niece", "Reyes gifts"),
              note_chance=0.7),
    ),
    trips=(
        Trip(key="amsterdam-2026-10", place="Amsterdam", start=date(2026, 10, 9), nights=3,
             flight=("Vueling", (110, 180)), hotel=("Hotel Jordaan Canal", (130, 165)),
             restaurants=("Cafe Wildeman", "Foodhallen Stand", "Pancakes Prinsengracht"),
             meals_per_day=(2, 3), taxi=None),
    ),
    events=(
        Event(day=date(2026, 1, 21), category="health", merchant="Optica Ruzafa",
              amount=220.0, note="new glasses"),
        Event(day=date(2026, 3, 16), category="entertainment", merchant="Fallas Tickets",
              amount=35.0, note="mascleta balcony spot with friends"),
        Event(day=date(2026, 8, 22), category="car", merchant="Europcar", amount=146.0,
              note="rental car for the weekend in Altea", account="credit"),
    ),
    income_events=(
        IncomeEvent(day=date(2026, 7, 15), category="freelance", source="Academia Idiomas Sol",
                    amount=360.0, note="summer English classes"),
    ),
    day_trips=(
        DayTrip(key="xativa-2026-04-25", place="Xativa", day=date(2026, 4, 25), spends=(
            Spend(category="public_transport", merchant="Renfe", amount=9.6,
                  note="train to Xativa"),
            Spend(category="entertainment", merchant="Castell de Xativa", amount=6.0,
                  note="castle entrance"),
            Spend(category="eating_out", merchant="Casa La Abuela Xativa", amount=24.5,
                  note="arroz al horno in Xativa"),
            Spend(category="coffee", merchant="Horno Xativa", amount=3.2),
        )),
    ),
)  # fmt: skip

PIETER = Person(
    key="pieter", name="Pieter", city="Ghent", split="train", names="A",
    accounts=_accounts_a("Belgian bank"),
    salary=Salary(source="AZ Sint-Lucas", amount=3080.0, day=26, holiday_allowance_month=5),
    bills=(
        Bill(category="rent", merchant="Immo Ledeberg", day=1, amount=890.0),
        Bill(category="utilities", merchant="Vlaamse Energie", day=10, amount=135.0,
             vary=0.06, winter_extra=0.4),
        Bill(category="car", merchant="Polis Auto Verzekering", day=15, amount=48.2),
        Bill(category="subscriptions", merchant="Telenet Internet", day=18, amount=52.0),
        Bill(category="subscriptions", merchant="Disney+", day=24, amount=9.99,
             account="credit"),
    ),
    groceries=Groceries(shops=("Delhaize", "Colruyt", "Aldi"), visits_per_week=(1, 3),
                        basket=(6, 15), multi_shop_chance=0.15),
    habits=(
        Habit(category="car", merchants=("TotalEnergies", "Q8"), per_month=(2, 4),
              amount=(45, 78), notes=("fuel before night shift",), note_chance=0.1),
        Habit(category="car", merchants=("Parking Ghent Centre",), per_month=(0, 3),
              amount=(3, 12)),
        Habit(category="eating_out", merchants=("Frituur De Gouden Saus", "Brasserie Pakhuis",
                                               "Pizza Napoli Gent"),
              per_month=(2, 4), amount=(11, 55), december=1.5,
              notes=("fries after night shift", "dinner with my brother"), note_chance=0.3),
        Habit(category="coffee", merchants=("Koffiebar Korenmarkt",), per_month=(2, 6),
              amount=(2.8, 4.9)),
        Habit(category="household", merchants=("Brico", "Action"), per_month=(0, 2),
              amount=(6, 55)),
        Habit(category="health", merchants=("Apotheek Sint-Pieters",), per_month=(1, 3),
              amount=(5, 35)),
        Habit(category="entertainment", merchants=("KAA Gent tickets", "Kinepolis Gent"),
              per_month=(1, 3), amount=(14, 38)),
        Habit(category="clothes", merchants=("JBC", "C&A"), per_month=(0, 2), amount=(20, 80),
              refund_chance=0.15),
    ),
    trips=(
        Trip(key="provence-2026-08", place="Provence", start=date(2026, 8, 8), nights=6,
             flight=None, hotel=("Mas des Oliviers", (95, 120)),
             restaurants=("Bistrot du Village", "Creperie La Fontaine", "Le Petit Port"),
             meals_per_day=(1, 2), taxi=None),
    ),
    events=(
        Event(day=date(2026, 8, 7), category="car", merchant="TotalEnergies", amount=82.3,
              note="full tank for the drive to Provence"),
        Event(day=date(2026, 1, 28), category="health", merchant="Tandarts Ledeberg",
              amount=140.0, note="dentist, two fillings"),
        Event(day=date(2026, 4, 24), category="car", merchant="Garage Van Damme", amount=412.6,
              note="car service and new brake pads"),
        Event(day=date(2025, 12, 12), category="electronics", merchant="Vanden Borre",
              amount=699.0, note="new TV", account="credit"),
    ),
    day_trips=(
        DayTrip(key="bruges-2026-07-11", place="Bruges", day=date(2026, 7, 11), spends=(
            Spend(category="car", merchant="Parking Centrum Brugge", amount=12.0,
                  note="parking in Bruges"),
            Spend(category="entertainment", merchant="Boottochten Brugge", amount=15.0,
                  note="canal boat tour"),
            Spend(category="eating_out", merchant="Frituur Markt Brugge", amount=11.4),
            Spend(category="gifts", merchant="Chocolaterie Sukerbuyc", amount=18.9,
                  note="chocolates for mum"),
        )),
    ),
)  # fmt: skip

# ---------- test people (category name set B, different account names) ----------

MARTA = Person(
    key="marta", name="Marta", city="Lisbon", split="test", names="B",
    accounts=_accounts_b("Portuguese bank"),
    salary=None,  # freelancer: income comes from clients at irregular times
    bills=(
        Bill(category="rent", merchant="Senhorio Graca Lda", day=2, amount=980.0),
        Bill(category="utilities", merchant="Energia Atlantica", day=12, amount=58.0,
             vary=0.12, winter_extra=0.2),
        Bill(category="subscriptions", merchant="Adobe Creative Cloud", day=6, amount=24.59,
             account="credit"),
        Bill(category="subscriptions", merchant="NOS Movel", day=14, amount=19.99),
        Bill(category="sport", merchant="Yoga Shala Graca", day=1, amount=55.0),
        Bill(category="public_transport", merchant="Navegante", day=1, amount=40.0,
             note="monthly transit pass"),
    ),
    groceries=Groceries(shops=("Pingo Doce", "Continente", "Lidl"), visits_per_week=(2, 4),
                        basket=(3, 8), avoid=("meat", "fish")),
    market=Market(name="Mercado de Campo de Ourique", weekday=5, chance=0.5, buys=(
        MarketBuy(note="veg", group="fruit_veg", amount=(5, 13)),
        MarketBuy(note="queijo da serra", group="dairy", amount=(9, 17)),
        MarketBuy(note="pasteis de nata", group="sweets", amount=(3, 7)),
        MarketBuy(note="bread", group="bakery", amount=(2, 5)),
    )),
    habits=(
        Habit(category="coffee", merchants=("Cafe Gracinha", "Fabrica Coffee Roasters"),
              per_month=(8, 15), amount=(1.0, 4.5)),
        Habit(category="eating_out", merchants=("Tasca do Chico", "Green Bowl Lisboa",
                                               "Ao 26 Vegan Food"),
              per_month=(3, 7), amount=(9, 38), summer=1.3,
              notes=("client lunch", "dinner with Ines"), note_chance=0.35),
        Habit(category="taxi", merchants=("Bolt",), per_month=(1, 3), amount=(5, 14),
              notes=("late from the client office", "too tired for the tram"), note_chance=0.5),
        Habit(category="public_transport", merchants=("CP Comboios", "Rede Expressos"),
              per_month=(0, 1), amount=(8, 30), notes=("train to Porto",), note_chance=0.6),
        Habit(category="electronics", merchants=("Worten", "Fnac"), per_month=(0, 1),
              amount=(12, 80), account="credit"),
        Habit(category="clothes", merchants=("Zara", "Vinted"), per_month=(0, 2),
              amount=(10, 60), refund_chance=0.2),
        Habit(category="health", merchants=("Farmacia Estrela",), per_month=(1, 2),
              amount=(5, 30)),
    ),
    income_habits=(
        Habit(category="freelance", merchants=("Atelier Norte", "Lisboa Design Week",
                                               "Brightside Agency"),
              per_month=(1, 3), amount=(650, 1900),
              notes=("logo project", "website illustrations", "brand refresh, part 2"),
              note_chance=0.6),
    ),
    trips=(
        Trip(key="barcelona-2026-03", place="Barcelona", start=date(2026, 3, 19), nights=3,
             flight=("Vueling", (70, 140)), hotel=("Hostal Gracia Verde", (75, 95)),
             restaurants=("Bar Canete Veg", "Teresa Carles", "Granja La Pallaresa"),
             meals_per_day=(2, 3), taxi=("Taxi Barcelona", (32, 40))),
    ),
    events=(
        Event(day=date(2026, 5, 4), category="electronics", merchant="Worten", amount=899.0,
              note="drawing tablet for work", account="credit"),
        Event(day=date(2026, 10, 15), category="health", merchant="Clinica Dentaria Graca",
              amount=65.0, note="dentist"),
        Event(day=date(2026, 6, 23), category="health", merchant="Oculista Graca",
              amount=180.0, note="new glasses"),
    ),
    income_events=(
        IncomeEvent(day=date(2026, 8, 20), category="other_income", source="Autoridade Tributaria",
                    amount=290.0, note="IRS refund"),
    ),
    day_trips=(
        DayTrip(key="sintra-2026-05-23", place="Sintra", day=date(2026, 5, 23), spends=(
            Spend(category="public_transport", merchant="CP Comboios", amount=4.7,
                  note="train to Sintra and back"),
            Spend(category="entertainment", merchant="Parques de Sintra", amount=20.0,
                  note="Pena palace"),
            Spend(category="eating_out", merchant="Tascantiga Sintra", amount=16.5),
            Spend(category="coffee", merchant="Piriquita", amount=5.6,
                  note="travesseiros, of course"),
        )),
    ),
)  # fmt: skip

TOM = Person(
    key="tom", name="Tom", city="Amsterdam", split="test", names="B",
    accounts=_accounts_b("Dutch online bank"),
    salary=Salary(source="Grachtenhuis Marketing BV", amount=2640.0, day=24,
                  holiday_allowance_month=5),
    bills=(
        Bill(category="rent", merchant="Room Rent De Pijp", day=1, amount=925.0),
        Bill(category="utilities", merchant="Amstel Energie", day=7, amount=64.0, vary=0.06,
             winter_extra=0.3),
        Bill(category="subscriptions", merchant="Spotify", day=11, amount=11.99,
             account="credit"),
        Bill(category="subscriptions", merchant="Netflix", day=19, amount=13.99,
             account="credit"),
        Bill(category="sport", merchant="Basic-Fit", day=2, amount=29.99),
    ),
    groceries=Groceries(shops=("Albert Heijn", "Dirk", "Lidl"), visits_per_week=(3, 5),
                        basket=(1, 6), multi_shop_chance=0.25, receipt_chance=0.7),
    habits=(
        Habit(category="eating_out", merchants=("Foodhallen", "Burger Bar De Pijp",
                                               "Thuisbezorgd", "Wok to Walk"),
              per_month=(4, 8), amount=(9, 38), december=1.4,
              notes=("drinks with the team", "Friday takeaway", "birthday borrel Daan"),
              note_chance=0.3),
        Habit(category="coffee", merchants=("Coffee Company", "Bagels & Beans"),
              per_month=(4, 9), amount=(2.9, 7.5)),
        Habit(category="taxi", merchants=("Uber", "Bolt"), per_month=(2, 5), amount=(12, 34),
              notes=("home after the party", "late, missed the last tram", "to Schiphol"),
              note_chance=0.5),
        Habit(category="public_transport", merchants=("GVB", "NS"), per_month=(4, 8),
              amount=(3.4, 19.0)),
        Habit(category="entertainment", merchants=("Paradiso", "Melkweg", "Pathe Tuschinski"),
              per_month=(1, 3), amount=(13, 45), summer=1.3),
        Habit(category="clothes", merchants=("Zalando", "Weekday", "Nike"), per_month=(0, 2),
              amount=(25, 110), account="credit", refund_chance=0.3),
        Habit(category="health", merchants=("Kruidvat", "Etos"), per_month=(1, 2),
              amount=(3, 18)),
        Habit(category="household", merchants=("HEMA", "IKEA Amsterdam"), per_month=(0, 2),
              amount=(5, 45)),
    ),
    trips=(
        Trip(key="london-2026-04", place="London", start=date(2026, 4, 3), nights=3,
             flight=("KLM", (140, 230)), hotel=("Shoreditch Lodge", (150, 190)),
             restaurants=("Dishoom Shoreditch", "Borough Market Stall", "The Old Fox Pub"),
             meals_per_day=(2, 3), taxi=None),
    ),
    events=(
        Event(day=date(2026, 4, 27), category="entertainment", merchant="Kingsday Festival",
              amount=55.0, note="Kingsday party tickets"),
        Event(day=date(2026, 6, 13), category="electronics", merchant="Coolblue", amount=279.0,
              note="new phone after I dropped mine", account="credit"),
        Event(day=date(2026, 11, 5), category="health", merchant="Huisartsenpraktijk De Pijp",
              amount=45.0, note="doctor visit, not covered"),
    ),
    day_trips=(
        DayTrip(key="haarlem-2026-09-12", place="Haarlem", day=date(2026, 9, 12), spends=(
            Spend(category="public_transport", merchant="NS", amount=9.2,
                  note="train to Haarlem"),
            Spend(category="entertainment", merchant="Frans Hals Museum", amount=20.0),
            Spend(category="eating_out", merchant="Jopenkerk Haarlem", amount=27.4,
                  note="beers and bitterballen in Haarlem"),
        )),
    ),
)  # fmt: skip

PEOPLE: tuple[Person, ...] = (LENA, JONAS, SOFIA, PIETER, MARTA, TOM)
