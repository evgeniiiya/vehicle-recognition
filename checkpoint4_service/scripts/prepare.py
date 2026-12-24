import argparse
import secrets
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from app.bundle import CHECKSUMS, verify_bundle

parser = argparse.ArgumentParser()
parser.add_argument("bundle", type=Path, nargs="?")
args = parser.parse_args()
out = root / "artifacts" / "resnet18"
out.mkdir(parents=True, exist_ok=True)
if args.bundle:
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, ZipFile(args.bundle) as archive:
        stage = Path(tmp)
        for name in CHECKSUMS:
            (stage / name).write_bytes(archive.read(name))
        verify_bundle(stage)
        for name in CHECKSUMS:
            (stage / name).replace(out / name)
verify_bundle(out)
print("ResNet-18: проверены веса, классификатор и метаданные.")

env = root / ".env"
if not env.exists():
    keys = {"ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD"}
    template = (root / ".env.example").read_text(encoding="utf-8").splitlines()
    with env.open("x", encoding="utf-8") as file:
        for line in template:
            key = line.partition("=")[0]
            print(f"{key}={secrets.token_hex(32)}" if key in keys else line, file=file)
    env.chmod(0o600)
    print("Создан .env.")
else:
    print("Используется существующий .env.")
