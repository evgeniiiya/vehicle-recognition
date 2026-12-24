BODY_TYPE_NAMES = {
    "compact": "Хэтчбек",
    "convertible": "Кабриолет",
    "coupe": "Купе",
    "sedan": "Седан",
    "station_wagon": "Универсал",
    "suv_pickup": "Внедорожник / кроссовер / пикап",
    "van": "Минивэн",
}


def body_type_name(code: str) -> str:
    return BODY_TYPE_NAMES.get(code, code)


def body_type_code(name: str) -> str:
    normalized = name.strip().casefold()
    return next(
        (code for code, label in BODY_TYPE_NAMES.items()
         if normalized in (code.casefold(), label.casefold())),
        name,
    )
