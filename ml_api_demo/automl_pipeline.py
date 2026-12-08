"""Step 4: A tiny AutoML pipeline that feeds the API.

Flow:  load data -> search several model families + hyperparameters (AutoML)
       -> evaluate best on held-out data -> QUALITY GATE vs current production model
       -> save new model atomically -> tell the API to hot-reload.

Run:  python automl_pipeline.py
      ADMIN_KEY=secret API_URL=http://127.0.0.1:8000 python automl_pipeline.py

Swap-in note: the `search()` function is the only AutoML-specific part. You can replace
its body with FLAML, AutoGluon, auto-sklearn, H2O AutoML, etc. Everything else
(gate, save, reload) stays the same.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import requests
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path("model")
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "change-me")
MIN_ACCURACY = 0.90          # absolute floor: never ship anything worse than this
MIN_IMPROVEMENT = 0.0        # new model must be >= current (raise to demand a real gain)
SEED = 42


def load_data():
    d = load_iris()
    return d.data, d.target, list(d.feature_names), list(d.target_names)


def search(X_train, y_train):
    """The 'AutoML' step: try several algorithms + hyperparameters with cross-validation."""
    candidates = {
        "random_forest": (
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": [50, 100, 200, 400], "max_depth": [None, 3, 5, 8],
             "min_samples_leaf": [1, 2, 4]},
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1, 0.3],
             "max_depth": [2, 3, 4]},
        ),
        "logistic_regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=2000))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
    }
    best_name, best_search = None, None
    for name, (estimator, grid) in candidates.items():
        s = RandomizedSearchCV(estimator, grid, n_iter=min(8, len(ParameterGrid(grid))),
                               cv=5, scoring="accuracy",
                               random_state=SEED, n_jobs=-1)
        s.fit(X_train, y_train)
        print(f"  {name:<20} cv_accuracy={s.best_score_:.4f}  params={s.best_params_}")
        if best_search is None or s.best_score_ > best_search.best_score_:
            best_name, best_search = name, s
    return best_name, best_search.best_estimator_, best_search.best_params_


def current_production_accuracy(X_test, y_test):
    """Score the model currently in production on the SAME held-out data."""
    path = MODEL_DIR / "model.joblib"
    if not path.exists():
        return None
    return accuracy_score(y_test, joblib.load(path).predict(X_test))


def atomic_save(model, metadata):
    """Write to temp files then rename, so the API never reads a half-written file."""
    MODEL_DIR.mkdir(exist_ok=True)
    tmp_model = MODEL_DIR / "model.joblib.tmp"
    tmp_meta = MODEL_DIR / "metadata.json.tmp"
    joblib.dump(model, tmp_model)                          # write fully, file is closed on return
    tmp_meta.write_text(json.dumps(metadata, indent=2))    # same for the metadata
    os.replace(tmp_model, MODEL_DIR / "model.joblib")      # then rename (works on Windows too)
    os.replace(tmp_meta, MODEL_DIR / "metadata.json")


def main():
    X, y, features, classes = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)

    print("1) AutoML search")
    name, model, params = search(X_train, y_train)

    new_acc = accuracy_score(y_test, model.predict(X_test))
    old_acc = current_production_accuracy(X_test, y_test)
    print(f"2) Held-out accuracy: new={new_acc:.4f} ({name}), current={old_acc}")

    print("3) Quality gate")
    if new_acc < MIN_ACCURACY:
        print(f"   REJECTED: {new_acc:.4f} < floor {MIN_ACCURACY}. Production unchanged.")
        return 1
    if old_acc is not None and new_acc < old_acc + MIN_IMPROVEMENT:
        print(f"   REJECTED: not better than current ({old_acc:.4f}). Production unchanged.")
        return 0
    print("   PASSED")

    print("4) Save (atomic)")
    metadata = {
        "model_name": f"iris-automl-{name}",
        "version": datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        "features": features,
        "classes": classes,
        "test_accuracy": round(float(new_acc), 4),
        "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                        for k, v in params.items()},
    }
    atomic_save(model, metadata)

    print("5) Tell the API to reload")
    try:
        r = requests.post(f"{API_URL}/reload", headers={"X-Admin-Key": ADMIN_KEY}, timeout=10)
        print("   ", r.status_code, r.json())
    except requests.RequestException as e:
        print(f"   API not reachable ({e}). Model is saved; it loads on next API start.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
