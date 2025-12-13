import torch
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
import torch.nn as nn
from utils4 import save_features, extract_features

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

# Dataset paths
train_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/train'
val_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/validation'
test_dir = '/media/intisar/dataset/CSE498rHSM/nabil/420k/test'

# Preprocessing
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load datasets
train_loader = DataLoader(datasets.ImageFolder(train_dir, transform=data_transforms), batch_size=32, shuffle=True)
val_loader = DataLoader(datasets.ImageFolder(val_dir, transform=data_transforms), batch_size=32, shuffle=False)
test_loader = DataLoader(datasets.ImageFolder(test_dir, transform=data_transforms), batch_size=32, shuffle=False)

# Modify the model to fine-tune selected layers
def modify_model_for_finetuning(model, layers_to_finetune):
    for name, param in model.named_parameters():
        param.requires_grad = False
        # Enable training for specified layers
        if any(layer in name for layer in layers_to_finetune):
            param.requires_grad = True
            print(f"Layer '{name}' set to trainable.")
    return model

# Fine-tune a model with selected layers
def fine_tune_model(model, train_loader, val_loader, layers_to_finetune, num_epochs=10, model_name='model'):
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001, weight_decay=1e-4)
    best_val_loss = float('inf')

    print(f"Starting fine-tuning for {model_name} with layers: {layers_to_finetune}")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}')
        
        # Validation step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        print(f'Validation Loss for {model_name}: {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_finetuned.pth')
            print(f"Best model saved for {model_name} with validation loss {val_loss:.4f}")

    print(f'Fine-tuning completed for {model_name}')

# Feature extraction function
def extract_and_save_features():
    # Define models with partial fine-tuning
    efficientnet_model = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1).to(device)
    efficientnet_model = modify_model_for_finetuning(efficientnet_model, layers_to_finetune=['classifier'])
    fine_tune_model(efficientnet_model, train_loader, val_loader, layers_to_finetune=['classifier'], model_name='efficientnet')

    vit_model = timm.create_model('vit_base_patch16_224', pretrained=True).to(device)
    vit_model = modify_model_for_finetuning(vit_model, layers_to_finetune=['head'])
    fine_tune_model(vit_model, train_loader, val_loader, layers_to_finetune=['head'], model_name='vit')

    swin_model = timm.create_model('swin_base_patch4_window7_224', pretrained=True).to(device)
    swin_model = modify_model_for_finetuning(swin_model, layers_to_finetune=['head'])
    fine_tune_model(swin_model, train_loader, val_loader, layers_to_finetune=['head'], model_name='swin')

    convnext_model = timm.create_model('convnext_base', pretrained=True).to(device)
    convnext_model = modify_model_for_finetuning(convnext_model, layers_to_finetune=['head'])
    fine_tune_model(convnext_model, train_loader, val_loader, layers_to_finetune=['head'], model_name='convnext')

    models = [efficientnet_model, vit_model, swin_model, convnext_model]
    model_names = ['efficientnet', 'vit', 'swin', 'convnext']

    # Extract features
    for model, model_name in zip(models, model_names):
        model.eval()
        print(f"Extracting features for {model_name}...")
        train_features, train_labels = extract_features(model, train_loader, device)
        val_features, val_labels = extract_features(model, val_loader, device)
        test_features, test_labels = extract_features(model, test_loader, device)

        # Save extracted features
        save_features(train_features, f'{model_name}_train_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
        save_features(val_features, f'{model_name}_val_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')
        save_features(test_features, f'{model_name}_test_features.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')

        # Save labels
        torch.save(train_labels, f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_train_labels.pth')
        torch.save(val_labels, f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_val_labels.pth')
        torch.save(test_labels, f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_test_labels.pth')
        print(f"Feature extraction completed and saved for {model_name}.")

if __name__ == "__main__":
    extract_and_save_features()

