import torch
from model import MultiTaskBERT
from train_utils import load_both_datasets, train_multitask
import os

# Make sure directories exist
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load tiny subset
tox_train, tox_val, emo_train, emo_val = load_both_datasets(batch_size=4)

# Take only the FIRST batch from each loader
tox_train_loader = [next(iter(tox_train))]
tox_val_loader   = [next(iter(tox_val))]
emo_train_loader = [next(iter(emo_train))]
emo_val_loader   = [next(iter(emo_val))]

model = MultiTaskBERT()

# Train 1 step only
model = train_multitask(
    model,
    tox_train_loader,
    tox_val_loader,
    emo_train_loader,
    emo_val_loader,
    epochs=1,
    lr=2e-5,
    device="cpu",
    save_path="checkpoints/test_model.pt",
    gradient_clip=1.0
)

print("SUCCESS: one-batch training works")
