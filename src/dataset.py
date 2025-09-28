import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
import torch.nn.functional as F

class UpscalingDataset(Dataset):
    def __init__(self, images_dir, scale_factor, patch_size, transform=None):
        self.images_dir = images_dir if os.path.exists(images_dir) else "dataset/train"
        self.scale_factor = scale_factor
        self.patch_size = patch_size
        self.transform = transform
        self.image_paths = [f for f in os.listdir(self.images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = os.path.join(self.images_dir, self.image_paths[idx])
        hr_image = Image.open(image_path).convert('RGB')

        if(self.transform):
            hr_image = self.transform(hr_image)
        else:
            hr_image = transforms.ToTensor()(hr_image)

        lr_size = self.patch_size // self.scale_factor
        hr_size = self.patch_size

        i = torch.randint(0, hr_image.shape[1] - hr_size, (1,)).item()
        j = torch.randint(0, hr_image.shape[2] - hr_size, (1,)).item()
        
        hr_patch = hr_image[:, i:i+hr_size, j:j+hr_size]

        lr_patch = F.interpolate(hr_patch.unsqueeze(0), 
                               size=(lr_size, lr_size), 
                               mode='bicubic', 
                               align_corners=False).squeeze(0)
        
        return lr_patch, hr_patch
       
        