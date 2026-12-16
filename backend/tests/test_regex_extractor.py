import pytest

from app.llm import extract_listing, listing_from_fields, regex_extract_listing


@pytest.mark.parametrize(
    "text, qty, city, price",
    [
        ("Продам евро поддоны 50 шт, 2500 тг/шт, Алматы", 50, "Almaty", 125000),
        ("Поддоны б/у 120 шт. 150 000 тенге за всё. г. Астана", 120, "Astana", 150000),
        ("Поддоны 1200х800, в наличии 200 штук, цена 1800, Караганда", 200, "Karaganda", 360000),
        ("Поддон сатамын, 30 дана, бағасы 2000 теңге, Шымкент", 30, "Shymkent", 60000),
        ("Pallets for sale, 40 pcs, 3000 tg each, Almaty", 40, "Almaty", 120000),
        ("Отдам партию поддонов за 150к тг, около 60 поддонов, Актобе", 60, "Aktobe", 150000),
        ("Итого: 90 000 тг за 40 поддонов. Нур-Султан", 40, "Astana", 90000),
        ("Поддоны, 2500 тг за 1 шт, 70 шт, Усть-Каменогорск", 70, "Ust-Kamenogorsk", 175000),
        ("Европоддоны 100 поддонов по 3 тыс. тг, Павлодар", 100, "Pavlodar", 300000),
        ("Поддоны 25 шт, 50 000 ₸ за все", 25, None, 50000),
    ],
)
def test_regex_examples(text, qty, city, price):
    lst = regex_extract_listing(text)
    assert lst.claimed_quantity == qty
    assert lst.city == city
    assert lst.seller_price == price
    assert lst.currency == "KZT"


def test_per_unit_price_without_quantity_gives_no_lot_price():
    lst = regex_extract_listing("Поддоны деревянные, цена за шт 2 200 тг, самовывоз")
    assert lst.claimed_quantity is None
    assert lst.seller_price is None
    assert lst.currency is None


def test_nothing_found():
    lst = regex_extract_listing("Продаю поддоны. Звоните.")
    assert lst.model_dump() == {
        "claimed_quantity": None,
        "city": None,
        "seller_price": None,
        "currency": None,
    }


def test_extract_listing_uses_regex_without_provider():
    lst = extract_listing("Продам 50 шт, 2500 тг/шт, Алматы")
    assert lst.seller_price == 125000


def test_listing_from_fields_multiplies_unit_price():
    lst = listing_from_fields(
        {"claimed_quantity": 50, "city": "Алматы", "seller_price": None, "unit_price": 2500, "currency": "тг"}
    )
    assert lst.seller_price == 125000
    assert lst.city == "Almaty"
    assert lst.currency == "KZT"
