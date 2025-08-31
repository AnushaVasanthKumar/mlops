# utils.py
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn import datasets, metrics, svm
from sklearn.model_selection import train_test_split


# ---------- Data ----------
def load_digits_data():
    """Load the sklearn digits dataset."""
    return datasets.load_digits()


def flatten_images(images):
    """Flatten (n, 8, 8) images into (n, 64) feature vectors."""
    n_samples = len(images)
    return images.reshape((n_samples, -1))


def split_data(data, target, *, test_size=0.5, shuffle=False, random_state=None):
    """Train/test split."""
    return train_test_split(
        data, target, test_size=test_size, shuffle=shuffle, random_state=random_state
    )


# ---------- Modeling ----------
def build_classifier(*, gamma=0.001):
    """Create the SVC classifier (mirrors original example)."""
    return svm.SVC(gamma=gamma)


def train_classifier(clf, X_train, y_train):
    """Fit the classifier and return it for chaining."""
    cl
