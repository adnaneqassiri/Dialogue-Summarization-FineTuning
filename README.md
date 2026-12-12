# Fine-tuning FLAN-T5-small for dialogue summarization

CS 351 Project 05 compares a pretrained baseline, full fine-tuning, and LoRA on DialogSum. The [technical report](report/final_evaluation.pdf) explains the experiments and the model choice. The saved comparisons are in [results/](results/).

## Environment

Use Python 3.11. From the repository root, create a virtual environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the PyTorch wheel for your machine. The training logs record PyTorch 2.14.1 with CUDA 12.6 and BF16. The setup notebook records an NVIDIA RTX 4060 Laptop GPU. The saved test predictions were generated on CPU.

```bash
# CPU
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# Or CUDA 12.6
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

```bash
python -m pip install -r requirements.txt
```

The first run downloads the public [FLAN-T5-small model](https://huggingface.co/google/flan-t5-small/tree/0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab) and [DialogSum dataset](https://huggingface.co/datasets/knkarthick/dialogsum/tree/a968e7aee0602e257935f1321a02e4287f7d5848) at the revisions recorded in [experiment_config.py](notebooks/experiment_config.py).

## Load the saved models

The Git submission includes the LoRA adapter. If you received the separate `dialogsum-checkpoints.tar.gz` asset, extract it at the repository root to install the three full fine-tuning checkpoints.

```bash
tar -xzf dialogsum-checkpoints.tar.gz
CUDA_VISIBLE_DEVICES="" jupyter lab notebooks
```

Open `05-Final_Evaluation.ipynb` and run all cells to regenerate the held-out comparison and overlap audit. The notebook uses one prediction per test dialogue, with ROUGE averaged across three references. The 5,000-example model contributes to the validation comparison in notebook 03.

To summarize one dialogue with the selected model, run the setup cell in notebook 05 and then the cells defining `format_prompt`, `load_model`, and `generate_summaries`. Use this in a new cell.

```python
model = load_model(*model_configs["Full FT - all"])
dialogue = "#Person1#: Can you meet at two?\n#Person2#: Yes, I'll be there."
print(generate_summaries([dialogue], model)[0])
```

Select `"LoRA - all"` to load the saved adapter on top of the pinned base model.

## Retrain and evaluate

Launch Jupyter with a new output directory to keep each run separate. A BF16-capable CUDA GPU matches the reported training conditions.

```bash
DIALOGSUM_RUN_DIR="$PWD/runs/reproduction" jupyter lab notebooks
```

Open the notebooks in order and run all cells from the `notebooks/` working directory.

| Notebook | Experiment |
| --- | --- |
| `01-initiation.ipynb` | Inspect FLAN-T5-small and generate a first summary |
| `02-Baseline.ipynb` | Score the pretrained baseline on validation |
| `03-DataPrep_FullFinetuning.ipynb` | Clean splits and compare nested 1,000-example, 5,000-example, and full-data runs |
| `04-LoRA.ipynb` | Train a LoRA adapter and compare quality and resource use with full fine-tuning |
| `05-Final_Evaluation.ipynb` | Evaluate the saved checkpoints on the test split, audit overlap, and prepare the blind review worksheet |

The training notebooks reuse complete runs in the chosen directory. For a fresh run after an interruption, launch Jupyter with a new `DIALOGSUM_RUN_DIR`. Checkpoints, configurations, split IDs, learning histories, and predictions are written under that directory. Without the variable, the notebooks use the repository's `checkpoints/` and `results/` directories.
