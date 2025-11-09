# src/svm_kernels.py
import os
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# --- Подготовка данных ---
data = load_iris(as_frame=True)
X = data.data
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# --- Тестирование разных ядер ---
kernels = ["linear", "rbf", "poly"]
results = []

print("🔹 Тестирование разных ядер SVM:")

for kernel in kernels:
    model = SVC(kernel=kernel)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append((kernel, acc))
    print(f"Kernel = {kernel:7s} → Accuracy = {acc:.3f}")

# --- Сохранение результатов ---
report_dir = os.path.join(os.path.dirname(__file__), "..", "report")
os.makedirs(report_dir, exist_ok=True)

with open(os.path.join(report_dir, "svm_kernels_results.txt"), "w") as f:
    f.write("SVM Kernel Comparison Results\n")
    f.write("=============================\n")
    for kernel, acc in results:
        f.write(f"{kernel:10s}: {acc:.3f}\n")

print("\n✅ Результаты сохранены в report/svm_kernels_results.txt")
