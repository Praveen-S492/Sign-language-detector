import csv
from collections import Counter

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X, y = [], []
with open("Data/landmarks.csv") as f:
    for row in csv.reader(f):
        y.append(row[0])
        X.append([float(v) for v in row[1:]])
X, y = np.array(X), np.array(y)

counts = Counter(y)
print("Samples per letter:", dict(sorted(counts.items())))
if min(counts.values()) < 20:
    print("Warning: some letters have under 20 samples. Collect more.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=0)

# mirror every sample (negate the x values) so either hand works
flip = lambda A: A * np.tile([-1, 1], 21)
X_train = np.vstack([X_train, flip(X_train)])
y_train = np.concatenate([y_train, y_train])

clf = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=0)
clf.fit(X_train, y_train)
print(f"Test accuracy (as recorded): {clf.score(X_test, y_test):.3f}")
print(f"Test accuracy (mirrored):    {clf.score(flip(X_test), y_test):.3f}")

joblib.dump(clf, "Model/landmark_model.joblib")
print("Saved Model/landmark_model.joblib")
