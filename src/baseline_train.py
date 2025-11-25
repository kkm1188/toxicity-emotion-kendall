# baseline_train.py
"""
Baseline training script: Fine-tunes BERT on toxicity classification only.
Single-task learning on toxicity labels.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import os
import logging
from train_utils import load_toxicity_data, train_baseline
from model import BaselineBERT
import argparse
import pandas as pd
from pathlib import Path
from compute_weights import load_class_weights


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main training function for baseline."""
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted", type=str, default="False",
                        help="True/False — whether to use class-weighted loss.")
    args = parser.parse_args()

    # normalize string to bool
    weighted_flag = args.weighted.lower() == "true"


    ## CLASS WEIGHT LOGIC ##
    # if weighted_flag:
    #     logger.info("Loading class weights for toxicity labels...")

    #     # baseline should always use the NON-SAMPLED weights
    #     class_weights = load_class_weights(task="toxicity", sampled=False)

    #     logger.info(f"Class weights: {class_weights}")

    # else:
    #     class_weights = None
    #     logger.info("Not using class-weighted loss.")
    class_weights = None


    ## TRAIN MODEL ##
    # Hyperparameters
    BATCH_SIZE = 16
    EPOCHS = 3
    LEARNING_RATE = 2e-5
    MODEL_SAVE_PATH = "models/baseline_bert.pt"
    GRADIENT_CLIP = 1.0
    
    DEVICE = "cuda" if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {DEVICE}")

    try:
        logger.info("Loading toxicity data...")
        train_loader, val_loader = load_toxicity_data(batch_size=BATCH_SIZE)

        # -----------------------------
        # Compute class weights if needed
        # -----------------------------
        if weighted_flag:
            logger.info("Computing class weights from toxicity training data...")
            num_labels = 6
            label_sums = torch.zeros(num_labels)

            total_examples = 0
            for batch in train_loader:
                labels = batch["labels"]        # shape [B, 6]
                label_sums += labels.sum(dim=0) # count positives
                total_examples += labels.size(0)

            pos_counts = label_sums
            neg_counts = total_examples - pos_counts

            class_weights = neg_counts / (pos_counts + 1e-6)
            class_weights = class_weights.to(torch.float32).to(DEVICE)

            logger.info(f"Computed class weights: {class_weights}")
        else:
            class_weights = None
            logger.info("Not using class-weighted loss.")

        # -----------------------------
        # Initialize model with correct output size
        # -----------------------------

        logger.info("Initializing BaselineBERT model...")
        model = BaselineBERT(
            num_toxicity_labels=6,
            class_weights=class_weights
        )
        
        # Train model
        logger.info("Starting baseline training...")
        model = train_baseline(
            model,
            train_loader,
            val_loader,
            epochs=EPOCHS,
            lr=LEARNING_RATE,
            device=DEVICE,
            save_path=MODEL_SAVE_PATH,
            gradient_clip=GRADIENT_CLIP
        )
        
        logger.info(f"\nBaseline training complete! Model saved to {MODEL_SAVE_PATH}")
        
    except FileNotFoundError as e:
        logger.error(f"Data loading error: {e}")
        raise
    except Exception as e:
        logger.error(f"Training error: {e}")
        raise


if __name__ == "__main__":
    main()