import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


class FeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)

        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3
        )

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.features.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    @torch.no_grad()
    def forward(self, x):
        self.features.eval()
        return self.features(x)

    def extract(self, image):
        if not isinstance(image, Image.Image):
            image = Image.open(image)

        image = image.convert("RGB")
        tensor = self.transform(image).unsqueeze(0)
        device = next(self.parameters()).device

        return self.forward(tensor.to(device))

