import torch
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils import save_features, extract_features
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define dataset paths
train_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/train'
val_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/validation'
test_dir = '/media/intisar/dataset/CSE498rHSM/nabil/140k/test'

# Data transforms and dataloaders
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize for models
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_loader = DataLoader(datasets.ImageFolder(train_dir, transform=data_transforms), batch_size=32, shuffle=True)
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=data_transforms), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=data_transforms), batch_size=32, shuffle=False)

# Initialize models (Inception, EfficientNet-B3, ResNet)
inception_model = torch.hub.load('pytorch/vision:v0.10.0', 'inception_v3', weights='DEFAULT').to(device)
resnet_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', weights='DEFAULT').to(device)
efficientnet_model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1).to(device)

# Step 1: Extract features from all models for the training set
inception_features_train, train_labels = extract_features(inception_model, train_loader, device)
efficientnet_features_train, _ = extract_features(efficientnet_model, train_loader, device)
resnet_features_train, _ = extract_features(resnet_model, train_loader, device)

# Step 2: Extract features from all models for the validation set
inception_features_val, val_labels = extract_features(inception_model, val_loader, device)
efficientnet_features_val, _ = extract_features(efficientnet_model, val_loader, device)
resnet_features_val, _ = extract_features(resnet_model, val_loader, device)

# Step 3: Extract features from all models for the test set
inception_features_test, test_labels = extract_features(inception_model, test_loader, device)
efficientnet_features_test, _ = extract_features(efficientnet_model, test_loader, device)
resnet_features_test, _ = extract_features(resnet_model, test_loader, device)

# Step 4: Save extracted features and labels
save_features(inception_features_train, 'inception_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(efficientnet_features_train, 'efficientnet_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(resnet_features_train, 'resnet_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
torch.save(train_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/train_labels.npy')

save_features(inception_features_val, 'inception_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(efficientnet_features_val, 'efficientnet_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(resnet_features_val, 'resnet_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
torch.save(val_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/val_labels.npy')

save_features(inception_features_test, 'inception_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(efficientnet_features_test, 'efficientnet_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
save_features(resnet_features_test, 'resnet_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')
torch.save(test_labels, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/test_labels.npy')

print("Feature extraction complete. Features and labels are saved.")
