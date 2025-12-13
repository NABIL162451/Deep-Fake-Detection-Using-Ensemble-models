import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from utils import load_features, evaluate_classifier, save_metrics, plot_confusion_matrix, save_model, plot_learning_curves

# Step 1: Load the saved features and labels
inception_features_train = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_train_features.pth')
efficientnet_features_train = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_train_features.pth')
resnet_features_train = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_train_features.pth')

# Loading labels using torch.load (instead of np.load)
train_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/train_labels.npy')

inception_features_val = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_val_features.pth')
efficientnet_features_val = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_val_features.pth')
resnet_features_val = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_val_features.pth')

val_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/val_labels.npy')

inception_features_test = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/inception_test_features.pth')
efficientnet_features_test = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/efficientnet_test_features.pth')
resnet_features_test = load_features('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/resnet_test_features.pth')

test_labels = torch.load('/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models/test_labels.npy')

# Ensure the number of samples matches between features and labels
assert inception_features_train.shape[0] == train_labels.shape[0], f"Mismatch: {inception_features_train.shape[0]} samples, {train_labels.shape[0]} labels"
assert efficientnet_features_train.shape[0] == train_labels.shape[0], f"Mismatch: {efficientnet_features_train.shape[0]} samples, {train_labels.shape[0]} labels"
assert resnet_features_train.shape[0] == train_labels.shape[0], f"Mismatch: {resnet_features_train.shape[0]} samples, {train_labels.shape[0]} labels"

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
pca = PCA(n_components=100)  # Reduce to 100 components
train_features = pca.fit_transform(train_features)
val_features = pca.transform(val_features)
test_features = pca.transform(test_features)

# Check the explained variance ratio
explained_variance = np.sum(pca.explained_variance_ratio_)
print(f'Explained variance by 100 components: {explained_variance:.4f}')

# Step 5: Train a Logistic Regression classifier
classifier = LogisticRegression(max_iter=1000)
classifier.fit(train_features, train_labels)

# Step 6: Evaluate on training, validation, and test sets
train_metrics = evaluate_classifier(classifier, train_features, train_labels, set_name='Train')
val_metrics = evaluate_classifier(classifier, val_features, val_labels, set_name='Validation')
test_metrics = evaluate_classifier(classifier, test_features, test_labels, set_name='Test')

# Step 7: Save metrics
save_metrics(val_metrics, test_metrics, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation/ensemble_classifier_metrics.png')

# Step 8: Plot and save confusion matrices
plot_confusion_matrix(train_labels, classifier.predict(train_features), 'Ensemble_Classifier', 'Train', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')
plot_confusion_matrix(val_labels, classifier.predict(val_features), 'Ensemble_Classifier', 'Validation', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')
plot_confusion_matrix(test_labels, classifier.predict(test_features), 'Ensemble_Classifier', 'Test', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation')

# Step 9: Plot and save learning curves (if tracked)
train_loss, val_loss, train_acc, val_acc = [], [], [], []  # Example placeholders for learning curve
plot_learning_curves(train_loss, val_loss, train_acc, val_acc, '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/Evaluation', 'Ensemble_Classifier')

# Step 10: Save the trained classifier model
save_model(classifier, 'ensemble_classifier.pth', '/media/intisar/dataset/CSE498rHSM/nabil/code/ensemble/saved_models')

print("Model training and evaluation complete.")
