import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Function to extract features using a pre-trained model
def extract_features(model, loader, device):
    model.eval()  # Set model to evaluation mode
    features, labels = [], []
    with torch.no_grad():
        for inputs, label in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            features.append(outputs.cpu().numpy())
            labels.append(label.cpu().numpy())
    return np.concatenate(features), np.concatenate(labels)

# Function to save features
def save_features(features, filename, model_dir):
    torch.save(features, f'{model_dir}/{filename}')

# Function to load features (weights_only=False to handle future changes)
def load_features(filepath):
    return torch.load(filepath, weights_only=False)

# Function to evaluate a classifier and compute precision, recall, F1, and accuracy
def evaluate_classifier(model, features, labels, set_name='Test'):
    if isinstance(model, torch.nn.Module):
        with torch.no_grad():
            outputs = model(features)
            preds = (outputs > 0.5).float().cpu().numpy()
    else:
        preds = model.predict(features)
    
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    print(f'{set_name} Set Metrics: Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

# Function to save a model
def save_model(model, filename, model_dir):
    torch.save(model.state_dict(), f'{model_dir}/{filename}')

# Function to save evaluation metrics in a PNG file (tabular form)
def save_metrics(train_metrics, val_metrics, filename):
    metrics_df = pd.DataFrame([train_metrics, val_metrics], index=['Train', 'Validation'])
    fig, ax = plt.subplots(figsize=(6, 2))
    sns.heatmap(metrics_df, annot=True, fmt=".4f", cmap="Blues", cbar=False, ax=ax)
    plt.title("Train and Validation Set Metrics")
    plt.savefig(filename)
    plt.show()

# Function to save test set metrics in tabular form
def save_test_metrics(test_metrics, filename):
    metrics_df = pd.DataFrame([test_metrics], index=['Test'])
    fig, ax = plt.subplots(figsize=(6, 2))
    sns.heatmap(metrics_df, annot=True, fmt=".4f", cmap="Blues", cbar=False, ax=ax)
    plt.title("Test Set Metrics")
    plt.savefig(filename)
    plt.show()

# Function to plot confusion matrix
def plot_confusion_matrix(true_labels, pred_labels, model_name, set_name, save_path):
    cm = confusion_matrix(true_labels, pred_labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'{model_name} - {set_name} Confusion Matrix')
    plt.savefig(f'{save_path}/{model_name}_{set_name}_confusion_matrix.png')
    plt.show()

# Function to plot learning curves for loss and accuracy
def plot_learning_curves(train_loss, val_loss, train_acc, val_acc, save_path, model_name):
    epochs = range(1, len(train_loss) + 1)
    
    plt.figure()
    plt.plot(epochs, train_loss, 'r', label='Training Loss')
    plt.plot(epochs, val_loss, 'b', label='Validation Loss')
    plt.title(f'{model_name} - Training and Validation Loss')
    plt.legend()
    plt.savefig(f'{save_path}/{model_name}_loss_curve.png')
    
    plt.figure()
    plt.plot(epochs, train_acc, 'r', label='Training Accuracy')
    plt.plot(epochs, val_acc, 'b', label='Validation Accuracy')
    plt.title(f'{model_name} - Training and Validation Accuracy')
    plt.legend()
    plt.savefig(f'{save_path}/{model_name}_accuracy_curve.png')
    
    plt.show()
