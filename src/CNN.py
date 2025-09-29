import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset import UpscalingDataset
from PIL import Image
import torchvision.transforms as transforms

class CNN(nn.Module):
    def __init__(self, scale_factor):
        super(CNN, self).__init__()
        self.scale_factor = scale_factor

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.upscale_improve = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh()
        )
        

    def forward(self, x):
        features = self.feature_extractor(x)
        
        upscaled = F.interpolate(features, 
                               scale_factor=self.scale_factor, 
                               mode='bicubic', 
                               align_corners=False)
        
        improved = self.upscale_improve(upscaled)
        
        return improved

def train_model():
    scale_factor = 2
    batch_size = 8
    learning_rate = 1e-4
    num_epochs = 30
    patch_size = 96

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = CNN(scale_factor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.MSELoss()

    dataset = UpscalingDataset(images_dir='dataset/train/DIV2K_train', scale_factor=scale_factor, patch_size=patch_size)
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
