import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "dataset"

BATCH_SIZE = 6
IMAGE_SIZE = 300

EPOCHS = 40
LR = 1e-4

NUM_CLASSES = 5
MODEL_NAME = "efficientnet_b3"

MODEL_SAVE_PATH = "models/best_model.pth"