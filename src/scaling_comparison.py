# src/scaling_comparison.py
import os
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- Загрузка данных ---
data = load_wine(as_frame=True)
X = data.data
y = data.target

# --- Скалеры для сравнения ---
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler()
}

results = []

print("🔹 Сравнение влияния масштабирования на SVM:")

for scaler_name, scaler in scalers.items():
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    model = SVC()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append((scaler_name, acc))
    print(f"{scaler_name:15s} → Accuracy = {acc:.3f}")

# --- Сохранение результатов ---
report_dir = os.path.join(os.path.dirname(__file__), "..", "report")
os.makedirs(report_dir, exist_ok=True)

with open(os.path.join(report_dir, "scaling_comparison_results.txt"), "w") as f:
    f.write("Scaling Comparison Results\n")
    f.write("==========================\n")
    for scaler_name, acc in results:
        f.write(f"{scaler_name:15s}: {acc:.3f}\n")

print("\n✅ Результаты сохранены в report/scaling_comparison_results.txt")
