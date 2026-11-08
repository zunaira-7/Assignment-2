# Assignment 2 — Generative Models of Images

**Course:** Generative AI & LLM — Fall 2026  
**Assignment:** Assignment 2 — Generative Models of Images  
**Student:** [Zunaira Zaheer]  
**Student ID:** [Msds25049]  
**Instructor:** [Dr. Mohsein Ali]

This repository contains the Python implementation and experiment evidence for the DDPM programming component, together with `Report.pdf` containing the written solutions and analysis for Questions 1–6.

## Repository contents

```text
Assignment_2_Submission/
├── diffusion.py                 # Completed DDPM forward/reverse process
├── unet.py                      # Completed U-Net forward pass
├── trainer.py                   # Provided training/evaluation pipeline
├── utils.py                     # Setup, training and visualization helpers
├── main.py                      # Command-line entry point
├── test_diffusion.py             # Instructor-provided test script
├── requirements.txt
├── README.md
├── Report.pdf
├── results/
│   ├── training_loss_1000_steps.png
│   ├── loss_and_fid_1000_steps.png
│   ├── training_loss_10000_steps.png
│   ├── generated_cats_10000_steps.png
│   ├── forward_diffusion.png
│   └── backward_diffusion.png
└── checkpoints/
    └── README.txt                # Google Drive checkpoint link goes here
```

The AFHQ image dataset and large model checkpoint are intentionally not committed to GitHub. The assignment requires the checkpoint to be stored on Google Drive.

## Environment

The experiment configuration recorded in the submitted run used:

| Parameter | Value |
|---|---:|
| Dataset | AFHQ, cat domain |
| Dataset images found | 5,153 |
| Image size | 32 × 32 |
| Channels | 3 |
| Batch size | 32 |
| Diffusion timesteps | 50 |
| U-Net initial dimension | 16 |
| U-Net dimension multipliers | `[1, 2, 4, 8]` |
| Learning rate | 0.001 |
| Noise schedule | Cosine schedule |
| Training loss | L1 noise-prediction loss |

## Setup

Use Python 3.10 or 3.11 and a PyTorch/torchvision build compatible with your GPU or CPU runtime.

1. Create and activate a virtual environment.
2. Install the appropriate PyTorch and torchvision build from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).
3. Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

4. Obtain the AFHQ dataset provided for this assignment. Arrange the cat images so the data loader can find them under:

```text
data/
└── train/
    └── cat/
        ├── image_001.jpg
        ├── image_002.jpg
        └── ...
```

If your dataset is stored elsewhere, pass its training directory through `--data_path`. Do not upload the dataset to this repository unless your instructor explicitly permits it.

## Reproducing the experiments

Run commands from the repository root.

### Question 6.1 — 1,000-step training loss

```bash
python main.py \
  --train_steps 1000 \
  --save_and_sample_every 100 \
  --save_folder ./results_6_1 \
  --data_path ./data/train \
  --dataloader_workers 2
```

### Question 6.2 — FID every 100 steps

```bash
python main.py \
  --train_steps 1000 \
  --save_and_sample_every 100 \
  --fid \
  --save_folder ./results_6_2 \
  --data_path ./data/train \
  --dataloader_workers 2
```

The FID run can take substantially longer than the loss-only run. It requires the training images and the `clean-fid` dependency.

### Question 6.3 — 10,000-step training

```bash
python main.py \
  --train_steps 10000 \
  --save_and_sample_every 1000 \
  --save_folder ./results_6_3 \
  --data_path ./data/train \
  --dataloader_workers 2
```

The training script saves its checkpoint as `results_6_3/model.pt` and periodic sample grids in the experiment output directory.

### Questions 6.4 and 6.5 — Forward and backward diffusion visualizations

After the 10,000-step run has completed:

```bash
python main.py \
  --visualize \
  --load_path ./results_6_3/model.pt \
  --train_steps 10000 \
  --save_and_sample_every 1000 \
  --save_folder ./results_viz \
  --data_path ./data/train \
  --dataloader_workers 2
```

The visualizations should show the forward process at approximately 0%, 25%, 50%, 75%, and 99% of the 50 diffusion timesteps, and the reverse process from noise toward reconstructed images.

## Experiment evidence included

The `results/` directory contains the submitted screenshots/figures:

- `training_loss_1000_steps.png` — 1,000-step loss curve.
- `loss_and_fid_1000_steps.png` — loss and FID plots from the FID experiment.
- `training_loss_10000_steps.png` — 10,000-step loss curve.
- `generated_cats_10000_steps.png` — generated cat samples.
- `forward_diffusion.png` — forward noising visualization.
- `backward_diffusion.png` — reverse denoising visualization.

Approximate final values reported from the experiment evidence are a training loss of about **0.16746** for the 1,000-step run and **0.14501** for the 10,000-step run. The final FID read from the graph is approximately **117.5**. Intermediate FID values fluctuate, so the FID curve should be interpreted as a trend rather than a monotonic improvement.

## Tests

The starter project includes `test_diffusion.py`. Run:

```bash
python -m unittest test_diffusion.py
```

**Test-fixture note:** The uploaded starter-code archive did not include the `data.pt` fixture loaded by the instructor test script. Therefore, the full instructor test suite cannot be run from this repository alone. Run it when the instructor-provided fixture is available. Do not interpret a missing-fixture error as a passing test.

## Weights & Biases

The experiments were tracked with Weights & Biases. The visualization run referenced during report preparation is:

[Open the W&B visualization run](https://wandb.ai/zunairazaheer3-international-technology-university-/DDPM_AFHQ/runs/ea0z1r0y)

Log in using your own authorized W&B credentials. Never commit a W&B API key, password, or other secret to this repository.

## Model checkpoint — Google Drive

https://drive.google.com/file/d/10kPdNP2GBn0iHlb4tlFu7FBeTQJa2z-D/view?usp=sharing

The checkpoint file itself is intentionally excluded from Git because it is a large binary artifact.

## AI-use disclosure

**ChatGPT conversation:** https://chatgpt.com/share/6af09410-6368-83ee-a094-3fabaaa4ebe1


## Important notes

- The assignment specifies `.py` source files; the notebook used during experimentation is not included as assignment source code.
- The dataset is not redistributed in this repository.
- The notebook's experiment outputs are summarized in `Report.pdf`; the figures here are the submitted visual evidence.
- Review the code and report and make sure you can explain the implementation and results during evaluation.
