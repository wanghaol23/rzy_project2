#!/bin/bash

# --- Butterfly Classification Training Script ---

# Exit immediately if a command exits with a non-zero status.
set -e

# --- Configuration ---
# You can change the scheduler by modifying the SCHEDULER variable.
# Options:
#   - 'cosine': Standard cosine annealing learning rate.
#   - 'warmup_cosine': 5 epochs of linear warmup followed by cosine annealing.
SCHEDULER="warmup_cosine"
OUTPUT_DIR="checkpoints_dropout_384"

# --- Pre-flight Checks ---
# 1. Check if the Dataset directory exists.
if [ ! -d "Dataset" ]; then
    echo "Error: 'Dataset' directory not found."
    echo "Please ensure the dataset is correctly placed in the project root."
    exit 1
fi

# 2. Check if requirements are installed.
if ! python -c "import torch, torchvision, tqdm, sklearn, matplotlib" &> /dev/null; then
    echo "Dependencies not found. Installing from requirement.txt..."
    if [ -f "requirement.txt" ]; then
        pip install -r requirement.txt
    else
        echo "Error: requirement.txt not found. Cannot install dependencies."
        exit 1
    fi
fi


# --- Training Execution ---
echo "Starting training with scheduler: ${SCHEDULER}, saving to ${OUTPUT_DIR}"

# Run the training script with the specified scheduler.
# The output will be logged to the console, and the final model and plot will be saved.
python train.py --scheduler "${SCHEDULER}" --output_dir "${OUTPUT_DIR}"

echo "Training finished successfully."
echo "Training curve saved to training_curve.png"
echo "Checkpoints saved in the '${OUTPUT_DIR}' directory."

