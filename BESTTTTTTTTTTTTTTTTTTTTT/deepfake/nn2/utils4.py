import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

# Save features to file
def save_features(features, file_name, file_dir):
    file_path = f'{file_dir}/{file_name}'
    torch.save(features, file_path)
    print(f'Features saved to {file_path}')

# Save model
def save_model(model, file_name, file_dir):
    file_path = f'{file_dir}/{file_name}'
    torch.save(model.state_dict(), file_path)
    print(f'Model saved to {file_path}')

# Plot confusion matrix
def plot_confusion_matrix(true_labels, predicted_labels, model_name, set_name, save_dir):
    cm = confusion_matrix(true_labels, predicted_labels)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - {set_name} Set Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(f'{save_dir}/{model_name}_{set_name}_confusion_matrix.png')
    plt.close()
    print(f'Confusion matrix saved for {set_name} set as PNG')

# Save metrics for all sets
def save_metrics(train_metrics, val_metrics, test_metrics, file_path):
    metrics = {
        'Set': ['Train', 'Validation', 'Test'],
        'Accuracy': [train_metrics[0], val_metrics[0], test_metrics[0]],
        'Precision': [train_metrics[1], val_metrics[1], test_metrics[1]],
        'Recall': [train_metrics[2], val_metrics[2], test_metrics[2]],
        'F1 Score': [train_metrics[3], val_metrics[3], test_metrics[3]]
    }
    
    df = pd.DataFrame(metrics)
    plt.figure(figsize=(8, 4))
    sns.heatmap(df.set_index('Set'), annot=True, cmap='Blues', fmt='.4f')
    plt.title("Train, Validation, and Test Metrics")
    plt.savefig(file_path)
    plt.close()
    print(f'Metrics saved as PNG to {file_path}')

# Plot learning curves
def plot_learning_curves(train_loss, val_loss, train_acc, val_acc, save_dir, model_name):
    epochs = range(1, len(train_loss) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss curve
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'bo-', label='Train Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy curve
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, 'bo-', label='Train Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_learning_curves.png')
    plt.close()
    print(f'Learning curves saved to {save_dir}')

# Extract features from a model using a dataloader
def extract_features(model, dataloader, device):
    model.eval()
    features_list = []
    labels_list = []

    with torch.no_grad():  # Disable gradient calculation
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Get features from the model
            features = model(inputs)
            features_list.append(features.cpu())  # Store features on CPU to prevent memory issues
            labels_list.append(labels.cpu())  # Store labels on CPU

    # Concatenate all the features and labels
    features = torch.cat(features_list)
    labels = torch.cat(labels_list)

    return features, labels
