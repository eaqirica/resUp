import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset import UpscalingDataset
from PIL import Image
import torchvision.transforms as transforms

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # Skip connection
        out = self.relu(out)
        return out

class CNN(nn.Module):
    def __init__(self, scale_factor, num_residual_blocks=20):
        super(CNN, self).__init__()
        self.scale_factor = scale_factor
        self.num_channels = 3
        self.num_residual_blocks = num_residual_blocks

        # Initial feature extraction
        self.initial_conv = nn.Sequential(
            nn.Conv2d(self.num_channels, 64, 9, padding=4),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(num_residual_blocks)]
        )

        # Post-residual convolution
        self.post_residual_conv = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64)
        )

        # Upsampling layers
        subpixel_channels = 64 * (self.scale_factor ** 2)
        self.subpixel_conv = nn.Conv2d(64, subpixel_channels, 3, padding=1)
        
        # Final reconstruction
        self.reconstruction = nn.Conv2d(64, self.num_channels, 9, padding=4)
        

    def forward(self, x):
        # Initial feature extraction
        initial_features = self.initial_conv(x)
        
        # Pass through residual blocks
        residual_features = self.residual_blocks(initial_features)
        
        # Post-residual processing with skip connection
        post_residual = self.post_residual_conv(residual_features)
        features = initial_features + post_residual  # Global skip connection
        
        # Upsampling using sub-pixel convolution
        upsampled = self.subpixel_conv(features)
        upsampled = F.pixel_shuffle(upsampled, self.scale_factor)
        
        # Final reconstruction
        output = self.reconstruction(upsampled)
        
        return torch.tanh(output)

def train_model():
    scale_factor = 2
    batch_size = 32
    learning_rate = 1e-4
    num_epochs = 30
    patch_size = 96

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = CNN(scale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.MSELoss()

    dataset = UpscalingDataset(images_dir='dataset', scale_factor=scale_factor, patch_size=patch_size)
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

    torch.save(model.state_dict(), 'model.pth')
    print("Model saved")

def infer_model(image_path, output_path=None):
    scale_factor = 2
    image = Image.open(image_path).convert('RGB')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = CNN(scale_factor).to(device)
    model.load_state_dict(torch.load('model.pth', map_location=device))
    model.eval()

    image_tensor = transforms.ToTensor()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_image = model(image_tensor)
        
        # Convert tensor back to PIL Image
        pred_image = pred_image.squeeze(0).cpu()  # Remove batch dimension and move to CPU
        pred_image = torch.clamp(pred_image, 0, 1)  # Clamp values to [0, 1]
        pred_image = transforms.ToPILImage()(pred_image)
        
        # Save the image
        if output_path is None:
            output_path = image_path.replace('.', '_upscaled.')
        
        pred_image.save(output_path)
        print(f"Upscaled image saved to: {output_path}")

    return pred_image
