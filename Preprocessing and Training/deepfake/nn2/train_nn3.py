import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.optim import AdamW
from utils4 import save_model, save_metrics, plot_confusion_matrix, plot_learning_curves

# Neural network classifier
class ClassifierNN(nn.Module):
    def __init__(self, input_size):
        super(ClassifierNN, self).__init__()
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

# Load saved features
def load_saved_features():
    efficientnet_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_train_features.pth')
    vit_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_train_features.pth')
    swin_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_train_features.pth')
    convnext_train = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_train_features.pth')

    efficientnet_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_val_features.pth')
    vit_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_val_features.pth')
    swin_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_val_features.pth')
    convnext_val = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_val_features.pth')

    efficientnet_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/efficientnet_test_features.pth')
    vit_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/vit_test_features.pth')
    swin_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/swin_test_features.pth')
    convnext_test = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/convnext_test_features.pth')

    train_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/train_labels.npy')
    val_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/val_labels.npy')
    test_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2/test_labels.npy')

    train_features = torch.cat([efficientnet_train, vit_train, swin_train, convnext_train], dim=1)
    val_features = torch.cat([efficientnet_val, vit_val, swin_val, convnext_val], dim=1)
    test_features = torch.cat([efficientnet_test, vit_test, swin_test, convnext_test], dim=1)

    return train_features, val_features, test_features, train_labels, val_labels, test_labels

# Train the classifier
def train_classifier():
    train_features, val_features, test_features, train_labels, val_labels, test_labels = load_saved_features()

    # Standardize the features
    scaler = StandardScaler()
    train_features = scaler.fit_transform(train_features)
    val_features = scaler.transform(val_features)
    test_features = scaler.transform(test_features)

    # Create Datasets and Dataloaders
    train_dataset = TensorDataset(torch.tensor(train_features).float(), train_labels)
    val_dataset = TensorDataset(torch.tensor(val_features).float(), val_labels)
    test_dataset = TensorDataset(torch.tensor(test_features).float(), test_labels)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = ClassifierNN(input_size=train_features.shape[1]).cuda()

    criterion = nn.BCELoss()  # Binary classification
    optimizer = AdamW(model.parameters(), lr=0.0001)

    best_val_loss = float('inf')
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(50):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.cuda(), labels.float().unsqueeze(1).cuda()

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            preds = (outputs > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_losses.append(running_loss / len(train_loader))
        train_accs.append(correct / total)

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.cuda(), labels.float().unsqueeze(1).cuda()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = (outputs > 0.5).float()
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        val_losses.append(val_loss / len(val_loader))
        val_accs.append(val_correct / val_total)

        print(f'Epoch {epoch+1}/50 - Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_losses[-1]:.4f}, '
              f'Train Acc: {train_accs[-1]:.4f}, Val Acc: {val_accs[-1]:.4f}')

        # Save the best model
        if val_losses[-1] < best_val_loss:
            best_val_loss = val_losses[-1]
            save_model(model, 'best_classifier_model.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models2')

    # Plot learning curves
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation', 'ClassifierNN')

    # Evaluation on Test Set
    model.eval()
    test_preds, test_correct, test_total = [], 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.cuda(), labels.float().unsqueeze(1).cuda()
            outputs = model(inputs)
            preds = (outputs > 0.5).float()
            test_preds.extend(preds.cpu().numpy())
            test_correct += (preds == labels).sum().item()
            test_total += labels.size(0)

    test_accuracy = test_correct / test_total
    test_precision = precision_score(test_labels.cpu(), test_preds)
    test_recall = recall_score(test_labels.cpu(), test_preds)
    test_f1 = f1_score(test_labels.cpu(), test_preds)

    print(f'Test Metrics - Accuracy: {test_accuracy:.4f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f}, F1: {test_f1:.4f}')
    
    # Save metrics and confusion matrix
    save_metrics([train_accs[-1], train_accs[-1], test_accuracy], [val_accs[-1], val_accs[-1], test_accuracy],
                 [test_accuracy, test_precision, test_recall, test_f1],
                 '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation/test_metrics.png')

    plot_confusion_matrix(test_labels.cpu(), test_preds, 'ClassifierNN', 'Test', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')

if __name__ == "__main__":
    train_classifier()
