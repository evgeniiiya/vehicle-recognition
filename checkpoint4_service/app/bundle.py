import hashlib
from pathlib import Path

CHECKSUMS = {
    "resnet18_encoder.pt": "a11c77d2203511fc61737de52682699f5b09cb291b35894749a3eeab5a200e20",
    "body_type_resnet_logreg.joblib": "44f3755a9fc06392f90bdf9eeab0c0d7c164f205ae08383010d907d95d650531",
    "model_metadata.json": "3560a165c28f35e27a24fc37d708eb8251b0ae9c8bb1ea73bc90223346a55caa",
    "forward_smoke.json": "4376ed772f44f0830d44b6fc77a46d94e4585f134140da536f92af16e999289e",
}


def verify_bundle(directory: Path) -> None:
    for name, expected in CHECKSUMS.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Нет файла {path}. Запустите scripts/prepare.py с архивом модели.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Файл {name} не соответствует версии модели для чекпойнта 4")
