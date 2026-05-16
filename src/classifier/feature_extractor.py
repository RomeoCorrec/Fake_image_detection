import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class DINOv2Extractor:
    def __init__(self, model_name: str = "facebook/dinov2-small"):
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def extract(self, image: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(image[..., ::-1])  # BGR → RGB
        inputs = self.processor(images=pil, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().numpy()
