import json
import os
from pathlib import Path


MODEL_NAME = "google/flan-t5-small"
MODEL_REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
DATASET_NAME = "knkarthick/dialogsum"
DATASET_REVISION = "a968e7aee0602e257935f1321a02e4287f7d5848"

# A separate directory lets a fresh run keep the submitted artifacts intact.
EXPERIMENT_DIR = Path(os.environ.get("DIALOGSUM_RUN_DIR", "..")).expanduser()
CHECKPOINTS_DIR = EXPERIMENT_DIR / "checkpoints"
RESULTS_DIR = EXPERIMENT_DIR / "results"


def load_or_train(run, train, train_dataset, validation_dataset, files):
    checkpoint_dir = CHECKPOINTS_DIR / run
    results_dir = RESULTS_DIR / run
    best_dir = checkpoint_dir / "best"
    result_files = ("metrics.json", "config.json", "history.csv", "training_ids.csv",
                    "validation_ids.csv")
    if all((best_dir / name).is_file() for name in files) and all(
        (results_dir / name).is_file() for name in result_files
    ):
        print(f"Using saved run {run}")
        return json.loads((results_dir / "metrics.json").read_text())

    return train(train_dataset, validation_dataset, checkpoint_dir, results_dir)
