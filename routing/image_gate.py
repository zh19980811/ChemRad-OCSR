"""Run the frozen DECIMER classifier in its own CPU Python environment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def classify(image_path):
    python = os.environ.get("CHEMRAD_CLASSIFIER_PYTHON")
    model = os.environ.get("CHEMRAD_CLASSIFIER")
    if not python or not model:
        raise RuntimeError("Set CHEMRAD_CLASSIFIER_PYTHON and CHEMRAD_CLASSIFIER for automatic image routing.")
    with tempfile.TemporaryDirectory() as folder:
        inputs = Path(folder) / "inputs.json"
        output = Path(folder) / "result.json"
        path = Path(image_path).resolve()
        inputs.write_text(json.dumps([{"image_path": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]))
        subprocess.run([python, str(Path(__file__).with_name("classify.py")), "--model", model,
                        "--inputs", str(inputs), "--output", str(output)], check=True, timeout=180)
        return json.loads(output.read_text(encoding="utf-8"))["images"][0]
