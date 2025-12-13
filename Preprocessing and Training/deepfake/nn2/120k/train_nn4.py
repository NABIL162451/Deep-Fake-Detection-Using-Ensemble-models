import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils4 import save_model, plot_learning_curves, plot_confusion_matrix, save_metrics

# Ensure directories exist
def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# Set device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define neural network classifier with dropout
class ClassifierNN(nn.Module):
    def __init__(self, input_size):
        super(ClassifierNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 1)
        self.dropout = nn.Dropout(0.6)
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(x)
        x = self.leaky_relu(self.fc2(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x

# Function to train the classifier
def train_classifier(train_loader, val_loader, test_loader, input_size, model_name):
    # Define directories for saving results
    eval_dir = '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation'
    model_save_dir = '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2'
    ensure_dir(eval_dir)
    ensure_dir(model_save_dir)

    model = ClassifierNN(input_size).to(device)
    criterion = nn.BCELoss()
    optimizer = AdamW(model.parameters(), lr=0.0001, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=7, verbose=True)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_loss = float('inf')
    patience, wait = 20, 0  # Increased early stopping patience to 20
    num_epochs = 100  # Increased number of epochs to 100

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

        print(f'{model_name} - Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, '
              f'Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')

        scheduler.step(val_loss)

        # Early stopping condition
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            save_model(model, f'{model_name}_best_model.pth', model_save_dir)
            print(f"Best model saved for {model_name}.")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping triggered.")
                break

    # Save learning curves
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, eval_dir, model_name)

    # Evaluate and save metrics, confusion matrix for each dataset
    for split_name, loader in zip(["train", "val", "test"], [train_loader, val_loader, test_loader]):
        acc, precision, recall, f1, preds, labels = evaluate(model, loader)

        # Save metrics as PNG
        save_metrics([acc, acc, acc], [[precision, precision, precision], [recall, recall, recall], [f1, f1, f1]],
                     os.path.join(eval_dir, f'{model_name}_{split_name}_metrics.png'))

        # Save confusion matrix as PNG
        plot_confusion_matrix(labels, preds, model_name, split_name, eval_dir)

# Function to evaluate model on a data loader and return metrics
def evaluate(model, data_loader):
    model.eval()
    all_preds, all_labels = [], []
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
            outputs = model(inputs)
            preds = (outputs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return accuracy, precision, recall, f1, all_preds, all_labels

if __name__ == "__main__":
    model_names = ['efficientnet', 'vit', 'swin', 'convnext']
    for model_name in model_names:
        # Load features and labels for the model
        train_features = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_train_features.pth')
        val_features = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_val_features.pth')
        test_features = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_test_features.pth')

        train_labels = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_train_labels.pth')
        val_labels = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_val_labels.pth')
        test_labels = torch.load(f'/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/{model_name}_test_labels.pth')

        # Create data loaders
        train_dataset = TensorDataset(train_features, train_labels)
        val_dataset = TensorDataset(val_features, val_labels)
        test_dataset = TensorDataset(test_features, test_labels)

        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        input_size = train_features.shape[1]
        
        # Train classifier for the model's features
        train_classifier(train_loader, val_loader, test_loader, input_size, model_name)

