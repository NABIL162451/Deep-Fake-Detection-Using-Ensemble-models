import torch
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils3 import save_features, extract_features
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define dataset paths (using the 420k augmented dataset)
train_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/train'
val_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/validation'
test_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/test'

# Preprocessing transforms only (no additional augmentation)
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize for models
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Standard normalization for models
])

# Load data from augmented 420k dataset without further augmentation
train_loader = DataLoader(datasets.ImageFolder(train_dir, transform=data_transforms), batch_size=32, shuffle=True)
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=data_transforms), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=data_transforms), batch_size=32, shuffle=False)

# Initialize existing models (Inception, EfficientNet-B3, ResNet)
inception_model = torch.hub.load('pytorch/vision:v0.10.0', 'inception_v3', weights='DEFAULT').to(device)
resnet_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', weights='DEFAULT').to(device)
efficientnet_model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1).to(device)

# Additional Models
vit_model = timm.create_model('vit_base_patch16_224', pretrained=True).to(device)  # Vision Transformer
swin_model = timm.create_model('swin_base_patch4_window7_224', pretrained=True).to(device)  # Swin Transformer
convnext_model = timm.create_model('convnext_base', pretrained=True).to(device)  # ConvNeXt

# Step 1: Extract features from all models for the training set
print("Starting feature extraction for Inception...")
inception_features_train, train_labels = extract_features(inception_model, train_loader, device)
print("Inception feature extraction complete.")
print("Starting feature extraction for efficientnet...")
efficientnet_features_train, _ = extract_features(efficientnet_model, train_loader, device)
print("Starting feature extraction for resnet...")
resnet_features_train, _ = extract_features(resnet_model, train_loader, device)
print("Starting feature extraction for vit...")
vit_features_train, _ = extract_features(vit_model, train_loader, device)
print("Starting feature extraction for swin...")
swin_features_train, _ = extract_features(swin_model, train_loader, device)
print("Starting feature extraction for convnext...")
convnext_features_train, _ = extract_features(convnext_model, train_loader, device)

# Step 2: Extract features from all models for the validation set
inception_features_val, val_labels = extract_features(inception_model, val_loader, device)
efficientnet_features_val, _ = extract_features(efficientnet_model, val_loader, device)
resnet_features_val, _ = extract_features(resnet_model, val_loader, device)
vit_features_val, _ = extract_features(vit_model, val_loader, device)
swin_features_val, _ = extract_features(swin_model, val_loader, device)
convnext_features_val, _ = extract_features(convnext_model, val_loader, device)

# Step 3: Extract features from all models for the test set
inception_features_test, test_labels = extract_features(inception_model, test_loader, device)
efficientnet_features_test, _ = extract_features(efficientnet_model, test_loader, device)
resnet_features_test, _ = extract_features(resnet_model, test_loader, device)
vit_features_test, _ = extract_features(vit_model, test_loader, device)
swin_features_test, _ = extract_features(swin_model, test_loader, device)
convnext_features_test, _ = extract_features(convnext_model, test_loader, device)

# Step 4: Save extracted features and labels in saved_models2
save_features(inception_features_train, 'inception_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(efficientnet_features_train, 'efficientnet_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(resnet_features_train, 'resnet_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(vit_features_train, 'vit_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(swin_features_train, 'swin_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(convnext_features_train, 'convnext_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
torch.save(train_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/train_labels.npy')

save_features(inception_features_val, 'inception_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(efficientnet_features_val, 'efficientnet_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(resnet_features_val, 'resnet_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(vit_features_val, 'vit_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(swin_features_val, 'swin_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(convnext_features_val, 'convnext_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
torch.save(val_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/val_labels.npy')

save_features(inception_features_test, 'inception_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(efficientnet_features_test, 'efficientnet_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(resnet_features_test, 'resnet_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(vit_features_test, 'vit_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(swin_features_test, 'swin_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
save_features(convnext_features_test, 'convnext_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
torch.save(test_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/test_labels.npy')

print("Feature extraction complete. Features and labels are saved.")

