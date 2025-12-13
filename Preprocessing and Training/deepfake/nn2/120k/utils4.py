import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pandas as pd

# Function to save extracted features
def save_features(features, file_name, save_dir):
    file_path = os.path.join(save_dir, file_name)
    torch.save(features, file_path)
    print(f'Features saved to {file_path}')
    
# Function to save the model
def save_model(model, file_name, save_dir):
    file_path = os.path.join(save_dir, file_name)
    torch.save(model.state_dict(), file_path)
    print(f'Model saved to {file_path}')

# Function to plot and save learning curves for loss and accuracy
def plot_learning_curves(train_loss, val_loss, train_acc, val_acc, save_dir, model_name):
    os.makedirs(save_dir, exist_ok=True)

    # Plot loss learning curve
    plt.figure()
    plt.plot(train_loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'{model_name} Learning Curves - Loss')
    plt.savefig(os.path.join(save_dir, f'{model_name}_learning_curves_loss.png'))
    plt.close()

    # Plot accuracy learning curve
    plt.figure()
    plt.plot(train_acc, label='Train Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title(f'{model_name} Learning Curves - Accuracy')
    plt.savefig(os.path.join(save_dir, f'{model_name}_learning_curves_accuracy.png'))
    plt.close()

# Function to plot and save confusion matrix as a heatmap
def plot_confusion_matrix(labels, preds, model_name, set_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f'{model_name} {set_name} Confusion Matrix')
    plt.savefig(os.path.join(save_dir, f'{model_name}_{set_name}_confusion_matrix.png'))
    plt.close()

# Function to save metrics as a heatmap
def save_metrics(accuracy, metrics, file_path):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # Create a DataFrame for better visualization
    metrics_data = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Train": [accuracy[0], metrics[0][0], metrics[1][0], metrics[2][0]],
        "Validation": [accuracy[1], metrics[0][1], metrics[1][1], metrics[2][1]],
        "Test": [accuracy[2], metrics[0][2], metrics[1][2], metrics[2][2]]
    }).set_index("Metric")

    # Plot as a heatmap
    plt.figure(figsize=(8, 4))
    sns.heatmap(metrics_data, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Evaluation Metrics")
    plt.savefig(file_path)
    plt.close()

# Function to save metrics as a heatmap for ensemble evaluation
def save_metrics_ENSEMBLE(metrics, file_path):
    # Prepare metrics data for a heatmap
    metrics_data = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Value": metrics
    }).set_index("Metric")

    # Plot as a heatmap
    plt.figure(figsize=(6, 2))
    sns.heatmap(metrics_data, annot=True, cmap="Blues", fmt=".4f")
    plt.title("Ensemble Evaluation Metrics")
    plt.savefig(file_path)
    plt.close()
