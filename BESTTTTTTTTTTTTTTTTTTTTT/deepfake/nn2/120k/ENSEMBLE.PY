import os
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from torch import nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from utils5 import plot_confusion_matrix, save_metrics, plot_learning_curves

# Define the classifier that will take concatenated features
class ConcatenatedFeatureClassifier(nn.Module):
    def __init__(self, input_size):
        super(ConcatenatedFeatureClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 1)
        self.dropout = nn.Dropout(0.5)
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(x)
        x = self.leaky_relu(self.fc2(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x

# Set paths for model storage and evaluation results
model_save_dir = '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2'
eval_dir = '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation'
os.makedirs(eval_dir, exist_ok=True)

# Load concatenated features from all models
def load_concatenated_features(model_names, split):
    feature_list, labels = [], None
    for model_name in model_names:
        features = torch.load(os.path.join(model_save_dir, f'{model_name}_{split}_features.pth'))
        feature_list.append(features)
        labels = torch.load(os.path.join(model_save_dir, f'{model_name}_{split}_labels.pth'))  # Assuming labels are the same
    concatenated_features = torch.cat(feature_list, dim=1)
    return concatenated_features, labels

# Train and evaluate the ensemble model using concatenated features
def train_ensemble(train_loader, val_loader, test_loader, input_size):
    model = ConcatenatedFeatureClassifier(input_size).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float('inf')
    patience, wait = 20, 0  # Early stopping patience
    num_epochs = 100

    for epoch in range(num_epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f'Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            torch.save(model.state_dict(), os.path.join(model_save_dir, 'ensemble_concat_best_model.pth'))
            print("Best model saved.")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    # Save learning curves
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, eval_dir, 'ensemble_concat')

    # Evaluate the model and save metrics
    evaluate_model(model, test_loader, eval_dir, 'ensemble_concat')

# Function to evaluate the model and save metrics
def evaluate_model(model, test_loader, save_dir, model_name):
    model.eval()
    all_preds, all_labels = [], []
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
            outputs = model(inputs)
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    # Print and save metrics
    print(f'Ensemble Model - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}')
    save_metrics([accuracy, precision, recall, f1], os.path.join(save_dir, f'{model_name}_metrics.png'))
    plot_confusion_matrix(all_labels, all_preds, model_name, 'test', save_dir)

# Main function to load data, concatenate features, and train/evaluate the ensemble
if __name__ == "__main__":
    model_names = ['efficientnet', 'vit', 'swin', 'convnext']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load concatenated features for each dataset split
    train_features, train_labels = load_concatenated_features(model_names, 'train')
    val_features, val_labels = load_concatenated_features(model_names, 'val')
    test_features, test_labels = load_concatenated_features(model_names, 'test')

    # Create data loaders
    train_loader = DataLoader(TensorDataset(train_features, train_labels), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_features, val_labels), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_features, test_labels), batch_size=64, shuffle=False)

    input_size = train_features.shape[1]  # Total input size after concatenation

    # Train and evaluate the ensemble model
    train_ensemble(train_loader, val_loader, test_loader, input_size)
