import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import pandas as pd

# Function to save extracted features
def save_features(features, file_name, file_dir):
    """
    Saves extracted features to the specified directory as a .pth file.
    
    Parameters:
    features (Tensor): Extracted feature tensor.
    file_name (str): Name of the file to save the features.
    file_dir (str): Directory where the file will be saved.
    """
    file_path = f'{file_dir}/{file_name}'
    torch.save(features, file_path)
    print(f'Features saved to {file_path}')

# Function to extract features using a model and dataloader
def extract_features(model, dataloader, device):
    """
    Extracts features using a pre-trained model for a given dataset.

    Parameters:
    model (torch.nn.Module): Model to extract features from.
    dataloader (torch.utils.data.DataLoader): DataLoader with the dataset.
    device (torch.device): Device to perform the computations on (CPU/GPU).
    
    Returns:
    Tensor: Concatenated extracted features.
    Tensor: Corresponding labels.
    """
    model.eval()  # Set the model to evaluation mode
    all_features = []
    all_labels = []

    with torch.no_grad():  # Disable gradient calculations
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            features = model(inputs)  # Extract features
            all_features.append(features.cpu())  # Store features on CPU
            all_labels.append(labels.cpu())  # Store labels on CPU

    all_features = torch.cat(all_features)  # Concatenate all feature batches
    all_labels = torch.cat(all_labels)  # Concatenate all label batches

    return all_features, all_labels

# Function to evaluate a classifier model
def evaluate_classifier(model, features, labels, set_name='Set'):
    """
    Evaluates the classifier and computes performance metrics (accuracy, precision, recall, F1).
    
    Parameters:
    model (torch.nn.Module): Classifier model.
    features (Tensor): Feature tensor for the dataset.
    labels (Tensor): Ground truth labels for the dataset.
    set_name (str): Name of the dataset being evaluated (Train/Validation/Test).
    
    Returns:
    Tuple: Accuracy, precision, recall, and F1 score.
    """
    model.eval()
    with torch.no_grad():
        outputs = model(features)
        preds = (outputs > 0.5).float()

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)

    print(f"{set_name} Set Metrics: Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

    return accuracy, precision, recall, f1

# Function to save train and validation metrics as a PNG
def save_metrics(train_metrics, val_metrics, file_path):
    """
    Saves training and validation metrics (accuracy, precision, recall, F1) as a heatmap in PNG format.
    
    Parameters:
    train_metrics (Tuple): Metrics for the training set.
    val_metrics (Tuple): Metrics for the validation set.
    file_path (str): File path to save the PNG.
    """
    metrics = {
        'Set': ['Train', 'Validation'],
        'Accuracy': [train_metrics[0], val_metrics[0]],
        'Precision': [train_metrics[1], val_metrics[1]],
        'Recall': [train_metrics[2], val_metrics[2]],
        'F1 Score': [train_metrics[3], val_metrics[3]]
    }
    
    df = pd.DataFrame(metrics)
    plt.figure(figsize=(8, 4))
    sns.heatmap(df.set_index('Set'), annot=True, cmap='Blues', fmt='.4f')
    plt.title("Train vs Validation Metrics")
    plt.savefig(file_path)
    print(f'Metrics saved as PNG to {file_path}')

# Function to save test metrics as a PNG
def save_test_metrics(test_metrics, file_path):
    """
    Saves test set metrics (accuracy, precision, recall, F1) as a heatmap in PNG format.
    
    Parameters:
    test_metrics (Tuple): Metrics for the test set.
    file_path (str): File path to save the PNG.
    """
    metrics = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Test Set': test_metrics
    }
    
    df = pd.DataFrame(metrics)
    plt.figure(figsize=(6, 2))
    sns.heatmap(df.set_index('Metric'), annot=True, cmap='Greens', fmt='.4f')
    plt.title("Test Set Metrics")
    plt.savefig(file_path)
    print(f'Test metrics saved as PNG to {file_path}')

# Function to plot confusion matrix
def plot_confusion_matrix(true_labels, predicted_labels, model_name, set_name, save_dir):
    """
    Plots and saves a confusion matrix as a PNG.
    
    Parameters:
    true_labels (Tensor): Ground truth labels.
    predicted_labels (Tensor): Predicted labels.
    model_name (str): Name of the model.
    set_name (str): Name of the dataset being evaluated (Train/Validation/Test).
    save_dir (str): Directory to save the PNG.
    """
    cm = confusion_matrix(true_labels, predicted_labels)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - {set_name} Set Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(f'{save_dir}/{model_name}_{set_name}_confusion_matrix.png')
    print(f'Confusion matrix saved for {set_name} set as PNG')

# Function to plot learning curves for loss and accuracy
def plot_learning_curves(train_loss, val_loss, train_acc, val_acc, save_dir, model_name):
    """
    Plots and saves the learning curves for training and validation loss and accuracy.
    
    Parameters:
    train_loss (List[float]): Training loss values over epochs.
    val_loss (List[float]): Validation loss values over epochs.
    train_acc (List[float]): Training accuracy values over epochs.
    val_acc (List[float]): Validation accuracy values over epochs.
    save_dir (str): Directory to save the PNG.
    model_name (str): Name of the model.
    """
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
    print(f'Learning curves saved to {save_dir}')

# Function to save the model
def save_model(model, file_name, file_dir):
    """
    Saves the trained model's state dictionary.
    
    Parameters:
    model (torch.nn.Module): The trained model to save.
    file_name (str): Name of the file to save the model.
    file_dir (str): Directory where the model will be saved.
    """
    file_path = f'{file_dir}/{file_name}'
    torch.save(model.state_dict(), file_path)
    print(f'Model saved to {file_path}')

