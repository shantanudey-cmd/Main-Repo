"""Step 3: Act as a CLIENT. Send requests to the running API.

Run (with the server already running in another terminal):  python test_client.py
"""
import sys

import requests

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

print("GET /health        ->", requests.get(f"{BASE}/health").json())
print("GET /model-info    ->", requests.get(f"{BASE}/model-info").json())

sample = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
r = requests.post(f"{BASE}/predict", json=sample)
print("POST /predict      ->", r.status_code, r.json())

batch = {"instances": [
    sample,
    {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
]}
r = requests.post(f"{BASE}/predict-batch", json=batch)
print("POST /predict-batch->", r.status_code, [p["predicted_class"] for p in r.json()])

# Bad input: API should REJECT it with 422, not crash
bad = {"sepal_length": -1, "sepal_width": "abc", "petal_length": 1.4}
r = requests.post(f"{BASE}/predict", json=bad)
print("POST bad input     ->", r.status_code, "(validation worked)" if r.status_code == 422 else "(unexpected!)")
