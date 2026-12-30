"""SIC Capstone: Breast Tumour Classification (educational demo, not a medical tool)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

data = load_breast_cancer()
X, y = data.data, 1 - data.target  # 1 = malignant, 0 = benign
print(f"Samples: {len(y)}, features: {X.shape[1]}, malignant: {y.sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "SVM": make_pipeline(StandardScaler(), SVC()),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

# Choose the model using training data only, so the test set stays unseen
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    scores[name] = cross_val_score(model, X_train, y_train, cv=cv).mean()
    print(f"{name}: CV accuracy = {scores[name]:.3f}")

best = max(scores, key=scores.get)
model = models[best].fit(X_train, y_train)
pred = model.predict(X_test)

print(f"\nBest model: {best}")
print(f"Test accuracy: {model.score(X_test, y_test):.3f}")
print(f"Malignant recall: {recall_score(y_test, pred):.3f}")
print(classification_report(y_test, pred, target_names=["benign", "malignant"]))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["benign", "malignant"], cmap="Blues")
plt.title(f"Confusion matrix: {best}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
