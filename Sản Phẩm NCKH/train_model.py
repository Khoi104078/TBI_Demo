import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ======================
# 1. Load dataset
# ======================
data = pd.read_csv("/kaggle/input/tbi-gcs-fim1/tbi_gcs_fim.csv")

# ======================
# 2. Chuyển FIMTOTA -> mức độ (đa lớp)
# ======================
def fim_to_class(x):
    if x <= 60:
        return 0   # Phục hồi kém
    elif x <= 90:
        return 1   # Phục hồi trung bình
    else:
        return 2   # Phục hồi tốt

data["FIM_CLASS"] = data["FIMTOTA"].apply(fim_to_class)

# ======================
# 3. X và y
# ======================
X = data[["GCS"]]
y = data["FIM_CLASS"]

# ======================
# 4. Chia dữ liệu
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ======================
# 5. Pipeline
# ======================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# ======================
# 6. Train
# ======================
pipeline.fit(X_train, y_train)

# ======================
# 7. Đánh giá
# ======================
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred))
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

# ======================
# 8. Mapping nhãn -> mức độ
# ======================
label_map = {
    0: "Phục hồi kém",
    1: "Phục hồi trung bình",
    2: "Phục hồi tốt"
}

# ======================
# 9. Output dự đoán CÓ MỨC ĐỘ + XÁC SUẤT
# ======================
y_prob = pipeline.predict_proba(X_test)

print("\nVí dụ kết quả dự đoán:")
for i in range(5):
    gcs = X_test.iloc[i].values[0]
    pred_class = y_pred[i]
    pred_label = label_map[pred_class]
    prob = y_prob[i]

    print(
        f"GCS = {gcs} → {pred_label} "
        f"(Kém={prob[0]:.2f}, TB={prob[1]:.2f}, Tốt={prob[2]:.2f})"
    )

# ======================
# 10. Lưu model
# ======================
os.makedirs("model", exist_ok=True)
joblib.dump(pipeline, "model/tbi_multiclass_model.pkl")

print("\n✅ Train xong - model đã lưu tại model/tbi_multiclass_model.pkl")