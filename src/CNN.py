import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, scale_factor):
        super(CNN, self).__init__()
        self.scale_factor = scale_factor

        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, 3, padding=1),
        )

        def forward(self, x):
            batch_size, channels, height, width = x.shape

            x_upscaled = F.interpolate(x, 
                                 scale_factor=self.scale_factor, 
                                 mode='bicubic', 
                                 align_corners=False)

            x_improved = self.conv_layers(x_upscaled)

            return torch.tanh(x_improved)