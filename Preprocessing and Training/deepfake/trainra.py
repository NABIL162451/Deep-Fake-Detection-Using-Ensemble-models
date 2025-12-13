import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from utils2 import evaluate_classifier, save_metrics, plot_confusion_matrix, save_model, plot_learning_curves, save_test_metrics
from torch.optim.lr_scheduler import ReduceLROnPlateau

# Define a more complex neural network with Dropout and Batch Normalization
class ImprovedNN(nn.Module):
    def __init__(self, input_size):
        super(ImprovedNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.4)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        return x

# Step 1: Load the saved features and labels
inception_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_train_features.pth')
efficientnet_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_train_features.pth')
resnet_features_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_train_features.pth')
train_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/train_labels.npy')

inception_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_val_features.pth')
efficientnet_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_val_features.pth')
resnet_features_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_val_features.pth')
val_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/val_labels.npy')

inception_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_test_features.pth')
efficientnet_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_test_features.pth')
resnet_features_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_test_features.pth')
test_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/test_labels.npy')

# Step 2: Concatenate features from different models
train_features = np.concatenate([inception_features_train, efficientnet_features_train, resnet_features_train], axis=1)
val_features = np.concatenate([inception_features_val, efficientnet_features_val, resnet_features_val], axis=1)
test_features = np.concatenate([inception_features_test, efficientnet_features_test, resnet_features_test], axis=1)

# Step 3: Standardize the concatenated features
scaler = StandardScaler()
train_features = scaler.fit_transform(train_features)  # Fit and transform the training features
val_features = scaler.transform(val_features)  # Transform validation features
test_features = scaler.transform(test_features)  # Transform test features

# Step 4: Apply PCA for dimensionality reduction
pca = PCA(n_components=2000)  # Apply PCA before t-SNE
train_features_pca = pca.fit_transform(train_features)
val_features_pca = pca.transform(val_features)
test_features_pca = pca.transform(test_features)

# Check the explained variance ratio
explained_variance = np.sum(pca.explained_variance_ratio_)
print(f'Explained variance by 50 components: {explained_variance:.4f}')

# Step 5: Apply t-SNE on PCA-reduced data for further dimensionality reduction
tsne = TSNE(n_components=2, random_state=42, n_iter=300, learning_rate=200, perplexity=30)

train_features = tsne.fit_transform(train_features_pca)
val_features = tsne.fit_transform(val_features_pca)
test_features = tsne.fit_transform(test_features_pca)

# Step 6: Train an improved neural network classifier with Dropout and Batch Normalization
input_size = train_features.shape[1]
model = ImprovedNN(input_size)
criterion = nn.BCELoss()
optimizer = Adam(model.parameters(), lr=0.00005)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=4, factor=0.1, verbose=True)
epochs = 30

# Convert to PyTorch tensors
train_features_tensor = torch.tensor(train_features, dtype=torch.float32)
train_labels_tensor = torch.tensor(train_labels, dtype=torch.float32).view(-1, 1)

val_features_tensor = torch.tensor(val_features, dtype=torch.float32)
val_labels_tensor = torch.tensor(val_labels, dtype=torch.float32).view(-1, 1)

test_features_tensor = torch.tensor(test_features, dtype=torch.float32)
test_labels_tensor = torch.tensor(test_labels, dtype=torch.float32).view(-1, 1)

# Create dataloaders
train_dataset = TensorDataset(train_features_tensor, train_labels_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Train the model
train_loss, val_loss, train_acc, val_acc = [], [], [], []
best_val_loss = float('inf')
early_stop_counter = 0
early_stop_limit = 7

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
    
    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        early_stop_counter = 0
    else:
        early_stop_counter += 1
        if early_stop_counter >= early_stop_limit:
            print("Early stopping due to no improvement in validation loss")
            break

# Step 7: Evaluate precision, recall, F1, and accuracy for Train, Validation, and Test sets
train_metrics = evaluate_classifier(model, train_features_tensor, train_labels_tensor, set_name='Train')
val_metrics = evaluate_classifier(model, val_features_tensor, val_labels_tensor, set_name='Validation')
test_metrics = evaluate_classifier(model, test_features_tensor, test_labels_tensor, set_name='Test')

# Step 8: Save metrics in tabular form as a PNG
save_metrics(train_metrics, val_metrics, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation/improved_nn_classifier_metrics_train_val.png')
save_test_metrics(test_metrics, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation/improved_nn_classifier_metrics_test.png')

# Step 9: Plot and save confusion matrices for all sets
plot_confusion_matrix(train_labels_tensor, model(train_features_tensor).cpu() > 0.5, 'ImprovedNN_Classifier', 'Train', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')
plot_confusion_matrix(val_labels_tensor, model(val_features_tensor).cpu() > 0.5, 'ImprovedNN_Classifier', 'Validation', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')
plot_confusion_matrix(test_labels_tensor, model(test_features_tensor).cpu() > 0.5, 'ImprovedNN_Classifier', 'Test', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')

# Step 10: Plot and save learning curves
plot_learning_curves(train_loss, val_loss, train_acc, val_acc, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation', 'ImprovedNN_Classifier')

# Save the model
save_model(model, 'improved_neural_network_classifier.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')

print("Neural network training complete.")
