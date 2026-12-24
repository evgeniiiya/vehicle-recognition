import json
from pathlib import Path
from typing import BinaryIO

import joblib
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

from app.body_types import BODY_TYPE_NAMES
from app.bundle import verify_bundle


class BodyTypeModel:
    def __init__(self, directory: Path) -> None:
        verify_bundle(directory)
        meta = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
        self.name = meta["model"]
        self.transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = torch.nn.Identity()
        state = torch.load(directory / meta["encoder_artifact"], map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(state)
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.classifier = joblib.load(directory / meta["artifact"])
        self.classes = [str(label) for label in self.classifier.classes_]
        if self.classifier.n_features_in_ != 512 or self.classes != meta["classes"]:
            raise ValueError("Классификатор не соответствует метаданным ResNet-18")
        if set(self.classes) != set(BODY_TYPE_NAMES):
            raise ValueError("Не совпадают классы модели и справочника кузовов")

    @torch.inference_mode()
    def predict(self, source: BinaryIO) -> str:
        with Image.open(source) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            batch = self.transform(rgb).unsqueeze(0)
        features = self.encoder(batch).numpy()
        return str(self.classifier.predict(features)[0])
