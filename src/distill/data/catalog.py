"""What can end up on a grocery receipt.

Each product has a short receipt name (`raw`, the way a till prints it), a clean
name, and a `group` (dairy, meat, sweets...). Item groups are what questions like
"how much did I spend on sweets?" are about.

The group is a **hidden label**: it is stored in the database but models never see
it. Like in the real Finance Agent, a model has to work out from names such as
"LU PRINCE 300G" or "CHOCOMEL 1L" which items are sweets. Some names are brand-only
on purpose, so this takes real knowledge.

Prices are typical euro shelf prices (placeholders; step 4c calibrates them).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Product:
    clean: str  # "semi-skimmed milk 1L"
    raw: str  # "SEMI SKIM MILK 1L"  (how the receipt prints it)
    group: str  # "dairy" (hidden from models)
    price: tuple[float, float]  # shelf price range: per piece, or per kg when sold by weight
    by_weight: bool = False  # True: sold per kg (loose fruit, meat at the counter)
    weight: int = 3  # how often people buy it (relative)

    @property
    def item_type(self) -> str:
        """Short product type, visible to models (Finance Agent's `item_type`): "milk"."""
        return ITEM_TYPE[self.clean]


# fmt: off
PRODUCTS: tuple[Product, ...] = (
    # dairy
    Product("semi-skimmed milk 1L", "SEMI SKIM MILK 1L", "dairy", (0.99, 1.29), weight=8),
    Product("Greek yoghurt 500g", "GREEK YOGH 500G", "dairy", (1.79, 2.49), weight=5),
    Product("Gouda cheese slices", "GOUDA SLICES 48+", "dairy", (2.49, 3.49), weight=5),
    Product("butter 250g", "BUTTER UNSALT 250G", "dairy", (2.19, 2.89), weight=3),
    Product("eggs 10 pack", "FREE RANGE EGGS 10", "dairy", (2.89, 3.59), weight=5),
    Product("Oatly Barista oat drink", "OATLY BARISTA 1L", "dairy", (2.29, 2.79), weight=3),
    Product("mozzarella", "MOZZARELLA 125G", "dairy", (0.99, 1.49), weight=3),
    Product("Chocomel chocolate milk", "CHOCOMEL 1L", "dairy", (2.19, 2.69), weight=1),
    # meat and fish
    Product("chicken breast", "CHICK BREAST FIL", "meat", (10.5, 13.9), by_weight=True, weight=5),
    Product("minced beef", "MINCED BEEF 500G", "meat", (4.49, 5.99), weight=4),
    Product("smoked bacon strips", "BACON STRIPS 150G", "meat", (2.09, 2.79), weight=2),
    Product("pork sausages", "PORK SAUSAGE 4PC", "meat", (2.99, 3.99), weight=2),
    Product("salmon fillet", "SALMON FILLET 2PC", "fish", (5.49, 7.49), weight=3),
    Product("tuna in water", "TUNA WATER 145G", "fish", (1.39, 1.89), weight=2),
    # fruit and vegetables
    Product("bananas", "BANANAS", "fruit_veg", (1.49, 1.99), by_weight=True, weight=6),
    Product("apples", "APPLES ELSTAR", "fruit_veg", (2.29, 2.99), by_weight=True, weight=5),
    Product("tomatoes", "TOMATOES VINE", "fruit_veg", (3.49, 4.49), by_weight=True, weight=5),
    Product("cucumber", "CUCUMBER", "fruit_veg", (0.69, 0.99), weight=4),
    Product("avocado", "AVOCADO RIPE", "fruit_veg", (0.99, 1.49), weight=3),
    Product("baby spinach 200g", "BABY SPINACH 200G", "fruit_veg", (1.79, 2.29), weight=3),
    Product("onions 1kg", "ONIONS 1KG", "fruit_veg", (1.19, 1.59), weight=3),
    Product("bell peppers 3 pack", "PEPPERS MIX 3PC", "fruit_veg", (2.19, 2.79), weight=3),
    Product("strawberries 400g", "STRAWBERRIES 400G", "fruit_veg", (2.49, 3.99), weight=2),
    # bakery
    Product("wholegrain bread", "WHOLEGR BREAD", "bakery", (2.19, 2.89), weight=6),
    Product("croissants 4 pack", "CROISSANT 4PC", "bakery", (1.99, 2.69), weight=2),
    Product("baguette", "BAGUETTE", "bakery", (0.89, 1.29), weight=3),
    # pantry
    Product("spaghetti 500g", "SPAGHETTI 500G", "pantry", (0.99, 1.49), weight=4),
    Product("basmati rice 1kg", "BASMATI RICE 1KG", "pantry", (2.29, 2.99), weight=3),
    Product("passata 500g", "PASSATA 500G", "pantry", (0.89, 1.29), weight=3),
    Product("olive oil 500ml", "OLIVE OIL EV 500ML", "pantry", (5.49, 7.49), weight=2),
    Product("peanut butter", "PEANUT BUTTER 350G", "pantry", (2.49, 3.29), weight=2),
    Product("oat flakes 500g", "OAT FLAKES 500G", "pantry", (0.99, 1.39), weight=3),
    Product("coffee beans 500g", "COFFEE BEANS 500G", "pantry", (5.99, 8.49), weight=2),
    # frozen
    Product("frozen pizza", "PIZZA MARGH FROZ", "frozen", (2.49, 3.99), weight=2),
    Product("frozen peas 750g", "PEAS FROZEN 750G", "frozen", (1.49, 1.99), weight=2),
    # sweets and snacks
    Product("Milka chocolate bar", "MILKA ALPINE 100G", "sweets", (1.49, 1.99), weight=4),
    Product("Haribo gummy bears", "HARIBO GOLDB 200G", "sweets", (1.39, 1.89), weight=3),
    Product("chocolate chip cookies", "CHOC CHIP COOKIES", "sweets", (1.79, 2.49), weight=3),
    Product("ice cream tub", "ICE CREAM VAN 900ML", "sweets", (3.49, 4.99), weight=2),
    Product("Tony's Chocolonely milk", "TONY CHOC MLK 180G", "sweets", (3.29, 3.99), weight=2),
    Product("LU Prince biscuits", "LU PRINCE 300G", "sweets", (2.29, 2.89), weight=2),
    Product("Kinder Bueno", "KINDER BUENO 2X", "sweets", (1.19, 1.59), weight=2),
    Product("crisps paprika", "CRISPS PAPRIKA 200G", "snacks", (1.69, 2.29), weight=3),
    Product("salted cashews", "CASHEWS SALTED 150G", "snacks", (2.49, 3.29), weight=2),
    # drinks
    Product("sparkling water 1.5L", "SPARKL WATER 1.5L", "drinks", (0.59, 0.89), weight=4),
    Product("orange juice 1L", "ORANGE JUICE 1L", "drinks", (1.99, 2.69), weight=3),
    Product("Coca-Cola Zero 1.5L", "COCA COLA ZERO 1.5L", "drinks", (1.89, 2.39), weight=2),
    Product("beer 6 pack", "PILSNER 6X330ML", "alcohol", (4.99, 6.99), weight=2),
    Product("Hertog Jan beer 6 pack", "HERTOG JAN 6X30CL", "alcohol", (5.49, 7.29), weight=1),
    Product("red wine", "RED WINE RIOJA", "alcohol", (5.99, 9.99), weight=2),
    # household and personal care (mixed baskets)
    Product("toilet paper 8 rolls", "TOILET PAPER 8R", "household", (3.49, 4.99), weight=2),
    Product("dishwasher tablets", "DISHW TABS 30PC", "household", (5.49, 7.99), weight=1),
    Product("laundry detergent", "LAUNDRY LIQ 1.4L", "household", (6.99, 9.99), weight=1),
    Product("kitchen roll", "KITCHEN ROLL 2R", "household", (1.99, 2.69), weight=2),
    Product("toothpaste", "TOOTHPASTE MINT", "personal_care", (1.79, 2.79), weight=1),
    Product("shampoo", "SHAMPOO 300ML", "personal_care", (2.49, 3.99), weight=1),
)
# fmt: on

# Finance Agent stores a short product type per receipt line ("ice cream", "milk").
# It is visible: a model sees "biscuits" and must still decide that it counts as sweets.
ITEM_TYPE: dict[str, str] = {
    "semi-skimmed milk 1L": "milk", "Greek yoghurt 500g": "yoghurt",
    "Gouda cheese slices": "cheese", "butter 250g": "butter", "eggs 10 pack": "eggs",
    "Oatly Barista oat drink": "oat drink", "mozzarella": "cheese",
    "Chocomel chocolate milk": "chocolate milk", "chicken breast": "chicken",
    "minced beef": "minced meat", "smoked bacon strips": "bacon", "pork sausages": "sausages",
    "salmon fillet": "salmon", "tuna in water": "canned tuna", "bananas": "bananas",
    "apples": "apples", "tomatoes": "tomatoes", "cucumber": "cucumber", "avocado": "avocado",
    "baby spinach 200g": "spinach", "onions 1kg": "onions", "bell peppers 3 pack": "peppers",
    "strawberries 400g": "strawberries", "wholegrain bread": "bread",
    "croissants 4 pack": "croissants", "baguette": "bread", "spaghetti 500g": "pasta",
    "basmati rice 1kg": "rice", "passata 500g": "tomato sauce", "olive oil 500ml": "olive oil",
    "peanut butter": "peanut butter", "oat flakes 500g": "oats", "coffee beans 500g": "coffee",
    "frozen pizza": "pizza", "frozen peas 750g": "peas", "Milka chocolate bar": "chocolate",
    "Haribo gummy bears": "candy", "chocolate chip cookies": "cookies",
    "ice cream tub": "ice cream", "Tony's Chocolonely milk": "chocolate",
    "LU Prince biscuits": "biscuits", "Kinder Bueno": "chocolate bar",
    "crisps paprika": "crisps", "salted cashews": "nuts", "sparkling water 1.5L": "water",
    "orange juice 1L": "juice", "Coca-Cola Zero 1.5L": "soft drink", "beer 6 pack": "beer",
    "Hertog Jan beer 6 pack": "beer", "red wine": "wine", "toilet paper 8 rolls": "toilet paper",
    "dishwasher tablets": "dishwasher tablets", "laundry detergent": "detergent",
    "kitchen roll": "kitchen roll", "toothpaste": "toothpaste", "shampoo": "shampoo",
}  # fmt: skip

ITEM_GROUPS: tuple[str, ...] = tuple(sorted({p.group for p in PRODUCTS}))
# Bottles that carry a deposit on the receipt in the Netherlands and Germany.
DEPOSIT_GROUPS = {"drinks", "alcohol"}
