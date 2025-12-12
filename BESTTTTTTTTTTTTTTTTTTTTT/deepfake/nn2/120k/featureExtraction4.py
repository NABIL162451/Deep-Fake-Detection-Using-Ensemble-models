import os
import torch
import timm
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from utils4 import save_features
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

# Set device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

# Dataset path
data_dir = '/media/intisar/dataset/CSE498rHSM/nabil/120k'

# Set split ratios
train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# Define transform (resize and normalization)
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load full dataset and split
full_dataset = datasets.ImageFolder(data_dir, transform=data_transform)
train_size = int(train_ratio * len(full_dataset))
val_size = int(val_ratio * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size
train_set, val_set, test_set = random_split(full_dataset, [train_size, val_size, test_size])

# Loaders for each split
train_loader = DataLoader(train_set, batch_size=16, shuffle=True, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=16, shuffle=False, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False, pin_memory=True)

# Extract features using the pre-trained model
def extract_features(model, loader):
    model.eval()
    features_list, labels_list = [], []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            # Forward pass through the model
            features = model(inputs)
            features_list.append(features.cpu())
            labels_list.append(labels.cpu())
            torch.cuda.empty_cache()  # Clear GPU cache if using CUDA

    return torch.cat(features_list), torch.cat(labels_list)

# Prepare and extract features for each model
def extract_and_save_features():
    models = {
        'efficientnet': efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1).to(device),
        'vit': timm.create_model('vit_base_patch16_224', pretrained=True).to(device),
        'swin': timm.create_model('swin_base_patch4_window7_224', pretrained=True).to(device),
        'convnext': timm.create_model('convnext_base', pretrained=True).to(device)
    }

    for model_name, model in models.items():
        print(f"Extracting features for {model_name}...")

        for split_name, loader in zip(["train", "val", "test"], [train_loader, val_loader, test_loader]):
            features, labels = extract_features(model, loader)
            save_features(features, f'{model_name}_{split_name}_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
            torch.save(labels, f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_{split_name}_labels.pth')
            print(f"Feature extraction completed and saved for {model_name} - {split_name}.")
        
        del model  # Free up memory after processing each model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    extract_and_save_features()

