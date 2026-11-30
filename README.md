# ResNet on CIFAR-10

Reproduces the CIFAR-10 experiments from the ResNet paper (Sec. 4.2): ResNet vs. plain networks at 20/32/44/56 layers.

## Setup

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/). On Linux, torch is installed from the CUDA 12.1 index.

```bash
uv sync
```

CIFAR-10 is downloaded to `data/` automatically on the first run.

## Run

Each ablation config in [configs/ablations.json](configs/ablations.json) is selected by index (0–3: ResNet-20/32/44/56, 4–7: plain-20/32/44/56) and trained with 3 seeds:

```bash
uv run python scripts/run_ablations.py <config_idx>   # e.g. 0 for ResNet-20
```

On a SLURM cluster, run all 8 configs (4 in parallel per GPU):

```bash
sbatch train.sh
```

Training: SGD (lr 0.1, momentum 0.9, weight decay 1e-4), 164 epochs, lr ÷10 at epochs 82 and 123. Runs on CUDA, MPS, or CPU.

## Outputs

- `results/{resnet|plain}_{layer}_seed_{seed}.json`: per-epoch train/test loss and error
- `logs/cfg{idx}.log`: training logs (when run via `train.sh`)

Plot the results with [scripts/plot_ablations.ipynb](scripts/plot_ablations.ipynb).

## Reference
[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
