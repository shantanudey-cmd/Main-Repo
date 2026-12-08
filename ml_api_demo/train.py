"""Step 1: Train a model and SAVE it to disk.

Run once:  python train.py
Output:    model/model.joblib  and  model/metadata.json
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Test accuracy: {accuracy:.3f}")

# Save the trained model (the "artifact" the API will load)
joblib.dump(model, MODEL_DIR / "model.joblib")

# Save metadata so the API can describe the model it is serving
metadata = {
    "model_name": "iris-random-forest",
    "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
    "features": list(data.feature_names),
    "classes": list(data.target_names),
    "test_accuracy": round(float(accuracy), 4),
}
(MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
print("Saved model/model.joblib and model/metadata.json")
