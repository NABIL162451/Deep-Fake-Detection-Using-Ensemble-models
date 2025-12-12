import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd

# Function to evaluate the classifier on a dataset and return the metrics
def evaluate_classifier(model, features_tensor, labels_tensor, set_name='Test'):
    model.eval()
    with torch.no_grad():
        outputs = model(features_tensor).cpu()
        preds = (outputs > 0.5).float()
    
    labels = labels_tensor.cpu().numpy()
    preds = preds.numpy()
    
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)
    
    print(f'{set_name} Set Metrics: Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }
    
    return metrics

# Function to save metrics as PNG in tabular form
def save_metrics(train_metrics, val_metrics, filepath):
    metrics_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Train Set': [train_metrics['accuracy'], train_metrics['precision'], train_metrics['recall'], train_metrics['f1']],
        'Validation Set': [val_metrics['accuracy'], val_metrics['precision'], val_metrics['recall'], val_metrics['f1']]
    })
    
    # Plot and save the table as an image
    plt.figure(figsize=(8, 4))
    plt.axis('tight')
    plt.axis('off')
    plt.table(cellText=metrics_df.values, colLabels=metrics_df.columns, cellLoc='center', loc='center')
    plt.savefig(filepath)
    print(f"Metrics saved at {filepath}")

# Function to save test metrics as PNG
def save_test_metrics(test_metrics, filepath):
    test_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score'],
        'Test Set': [test_metrics['accuracy'], test_metrics['precision'], test_metrics['recall'], test_metrics['f1']]
    })
    
    # Plot and save the table as an image
    plt.figure(figsize=(6, 3))
    plt.axis('tight')
    plt.axis('off')
    plt.table(cellText=test_df.values, colLabels=test_df.columns, cellLoc='center', loc='center')
    plt.savefig(filepath)
    print(f"Test metrics saved at {filepath}")

# Function to plot and save confusion matrices
def plot_confusion_matrix(y_true, y_pred, model_name, dataset_name, save_dir):
    cm = confusion_matrix(y_true.numpy(), y_pred.numpy())
    
    plt.figure(figsize=(6, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    plt.title(f'{model_name} Confusion Matrix ({dataset_name} Set)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    save_path = f'{save_dir}/{model_name}_{dataset_name}_confusion_matrix.png'
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved at {save_path}")

# Function to plot and save learning curves for loss and accuracy
def plot_learning_curves(train_loss, val_loss, train_acc, val_acc, save_dir, model_name):
    epochs = range(1, len(train_loss) + 1)
    
    # Plot loss
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, 'bo-', label='Training Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, 'bo-', label='Training Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Save the figure
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_learning_curves.png')
    plt.close()
    print(f"Learning curves saved at {save_dir}/{model_name}_learning_curves.png")

# Function to save the trained model
def save_model(model, filename, save_dir):
    save_path = f'{save_dir}/{filename}'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved at {save_path}")
