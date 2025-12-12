import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils3 import evaluate_classifier, save_metrics, plot_confusion_matrix, save_model, plot_learning_curves, save_test_metrics
import torch.cuda

# Define an improved neural network classifier with regularization and hidden layers
class ImprovedNN(nn.Module):
    def __init__(self, input_size):
        super(ImprovedNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 2048)
        self.bn1 = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, 1024)
        self.bn2 = nn.BatchNorm1d(1024)
        self.fc3 = nn.Linear(1024, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.fc4 = nn.Linear(512, 1)
        self.leaky_relu = nn.LeakyReLU(0.1)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.leaky_relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.leaky_relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.leaky_relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.sigmoid(self.fc4(x))
        return x

# Function to train a classifier
def train_classifier(model, train_loader, val_features_tensor, val_labels_tensor, epochs=50, patience=4):
    criterion = nn.BCELoss()
    optimizer = AdamW(model.parameters(), lr=0.00005, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=patience, factor=0.1)

    train_loss, val_loss, train_acc, val_acc = [], [], [], []
    min_val_loss = float('inf')
    early_stop_counter = 0
    early_stop_threshold = 10

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss /= len(train_loader)
        epoch_acc = correct / total
        train_loss.append(epoch_loss)
        train_acc.append(epoch_acc)

        print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}')

        # Validation
        model.eval()
        with torch.no_grad():
            outputs = model(val_features_tensor)
            val_epoch_loss = criterion(outputs, val_labels_tensor).item()
            preds = (outputs > 0.5).float()
            val_epoch_acc = (preds == val_labels_tensor).sum().item() / val_labels_tensor.size(0)
            val_loss.append(val_epoch_loss)
            val_acc.append(val_epoch_acc)

        print(f'Validation Loss: {val_epoch_loss:.4f}, Validation Accuracy: {val_epoch_acc:.4f}')

        scheduler.step(val_epoch_loss)

        # Early stopping
        if val_epoch_loss < min_val_loss:
            min_val_loss = val_epoch_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        if early_stop_counter >= early_stop_threshold:
            print("Early stopping triggered")
            break

    return model

# Load saved features and labels
def load_features_and_labels():
    # Load train features from different models
    inception_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/inception_train_features.pth')
    efficientnet_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_train_features.pth')
    resnet_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/resnet_train_features.pth')
    vit_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_train_features.pth')
    swin_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_train_features.pth')
    convnext_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_train_features.pth')
    train_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/train_labels.npy')

    # Load validation features from different models
    inception_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/inception_val_features.pth')
    efficientnet_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_val_features.pth')
    resnet_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/resnet_val_features.pth')
    vit_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_val_features.pth')
    swin_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_val_features.pth')
    convnext_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_val_features.pth')
    val_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/val_labels.npy')

    # Load test features from different models
    inception_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/inception_test_features.pth')
    efficientnet_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_test_features.pth')
    resnet_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/resnet_test_features.pth')
    vit_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_test_features.pth')
    swin_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_test_features.pth')
    convnext_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_test_features.pth')
    test_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/test_labels.npy')

    # Concatenate features from different models
    train_features = np.concatenate([inception_features_train, efficientnet_features_train, resnet_features_train,
                                     vit_features_train, swin_features_train, convnext_features_train], axis=1)
    val_features = np.concatenate([inception_features_val, efficientnet_features_val, resnet_features_val,
                                   vit_features_val, swin_features_val, convnext_features_val], axis=1)
    test_features = np.concatenate([inception_features_test, efficientnet_features_test, resnet_features_test,
                                    vit_features_test, swin_features_test, convnext_features_test], axis=1)

    return train_features, val_features, test_features, train_labels, val_labels, test_labels

# Standardize the concatenated features
def standardize_features(train_features, val_features, test_features):
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    val_features = scaler.transform(val_features)
    test_features = scaler.transform(test_features)

    return train_features, val_features, test_features

# Main function to train a single classifier
def train_single_classifier():
    # Load features and labels
    train_features, val_features, test_features, train_labels, val_labels, test_labels = load_features_and_labels()

    # Standardize features
    train_features, val_features, test_features = standardize_features(train_features, val_features, test_features)

    # Convert to PyTorch tensors
    train_features_tensor = torch.tensor(train_features, dtype=torch.float32)
    train_labels_tensor = torch.tensor(train_labels, dtype=torch.float32).view(-1, 1).clone().detach()

    val_features_tensor = torch.tensor(val_features, dtype=torch.float32)
    val_labels_tensor = torch.tensor(val_labels, dtype=torch.float32).view(-1, 1).clone().detach()

    test_features_tensor = torch.tensor(test_features, dtype=torch.float32)
    test_labels_tensor = torch.tensor(test_labels, dtype=torch.float32).view(-1, 1).clone().detach()

    # Initialize the classifier
    input_size = train_features.shape[1]
    model = ImprovedNN(input_size)

    # Create DataLoader for training
    train_dataset = TensorDataset(train_features_tensor, train_labels_tensor)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # Train the classifier
    print(f"Training classifier...")
    model = train_classifier(model, train_loader, val_features_tensor, val_labels_tensor)

    # Get the final predictions on the test set
    model.eval()
    with torch.no_grad():
        final_test_predictions = model(test_features_tensor)
        test_preds = (final_test_predictions > 0.5).float()

    # Evaluate the model on the test set
    def evaluate_model(predictions, labels_tensor, set_name):
        with torch.no_grad():
            accuracy = (predictions == labels_tensor).sum().item() / labels_tensor.size(0)
            precision = precision_score(labels_tensor.cpu(), predictions.cpu())
            recall = recall_score(labels_tensor.cpu(), predictions.cpu())
            f1 = f1_score(labels_tensor.cpu(), predictions.cpu())
        print(f'{set_name} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}')
        return accuracy, precision, recall, f1

    # Evaluate
    test_metrics = evaluate_model(test_preds, test_labels_tensor, "Test")

    # Save metrics and confusion matrices
    save_test_metrics(test_metrics, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation/improved_nn_classifier_metrics_test.png')
    plot_confusion_matrix(test_labels_tensor, test_preds.cpu(), 'ImprovedNN_Classifier', 'Test', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')

    print("Model training complete.")

# Run the training
train_single_classifier()

