import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset import UpscalingDataset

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

def train_model():
    scale_factor = 2
    batch_size = 8
    learning_rate = 1e-4
    num_epochs = 100
    patch_size = 96

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = CNN(scale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.MSELoss()

    dataset = UpscalingDataset(images_dir='dataset/train', scale_factor=scale_factor, patch_size=patch_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()

    for epoch in range(num_epochs):
        loss_mean = 0
        lm_count = 0

        train_tqdm = tqdm(dataloader, leave=True)

        for x_train, y_train in train_tqdm:
            x_train = x_train.to(device)
            y_train = y_train.to(device)

            pred_train = model(x_train)
            loss = criterion(pred_train, y_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lm_count += 1
            loss_mean = 1/lm_count * loss.item() + (1 - 1/lm_count) * loss_mean

            train_tqdm.set_description(f"Epoch {epoch+1}/{num_epochs} - Loss: {loss_mean:.4f}")

