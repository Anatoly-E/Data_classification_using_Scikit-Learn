# src/main.py
import os
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# --- Настройки путей ---
BASE_DIR = os.path.dirname(__file__)
REPORT_DIR = os.path.join(BASE_DIR, "..", "report")
os.makedirs(REPORT_DIR, exist_ok=True)

# --- 1. Загрузка данных ---
data = load_wine(as_frame=True)
df = data.frame

print("🔹 Загружен датасет Wine:")
print(df.head())

# --- 2. Предобработка ---
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Обучение моделей ---
models = {
    "SVM (RBF kernel)": SVC(kernel="rbf", random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = []

for name, model in models.items():
    print(f"\n🔸 Обучение модели: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Метрики
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred, average="weighted"),
        "Precision": precision_score(y_test, y_pred, average="weighted"),
        "Recall": recall_score(y_test, y_pred, average="weighted")
    }
    results.append(metrics)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=data.target_names,
        yticklabels=data.target_names
    )
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    # Сохранение графика
    filename = f"confusion_matrix_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"
    filepath = os.path.join(REPORT_DIR, filename)
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Confusion matrix сохранена: {filepath}")

# --- 4. Сохранение таблицы метрик ---
results_df = pd.DataFrame(results)
metrics_path = os.path.join(REPORT_DIR, "metrics_table.csv")
results_df.to_csv(metrics_path, index=False)
print(f"\n📊 Таблица метрик сохранена: {metrics_path}")

print("\n--- Результаты ---")
print(results_df)
