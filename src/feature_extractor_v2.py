import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        ).eval()

        self.backbone.requires_grad_(False)

        self.transform = transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    @torch.no_grad()
    def forward(self, x):

        net = self.backbone.eval()

        x = net.maxpool(
            net.relu(net.bn1(net.conv1(x)))
        )

        x = net.layer1(x)

        low = net.layer2(x)
        high = net.layer3(low)

        low = F.avg_pool2d(
            low, 3, stride=1, padding=1
        )

        high = F.avg_pool2d(
            high, 3, stride=1, padding=1
        )

        high = F.interpolate(
            high,
            size=low.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        return torch.cat([
            F.normalize(low, dim=1),
            F.normalize(high, dim=1)
        ], dim=1)

    def extract(self, image):

        if not isinstance(image, Image.Image):
            with Image.open(image) as source:
                image = source.convert('RGB')

        tensor = self.transform(
            image.convert('RGB')
        ).unsqueeze(0)

        device = next(self.parameters()).device

        return self.forward(tensor.to(device))

