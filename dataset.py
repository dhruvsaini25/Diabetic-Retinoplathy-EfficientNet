import os
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import config


def get_dataloaders():

    # -------------------- TRANSFORMS --------------------
    
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.8,1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.GaussianBlur(3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    transform_val = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # -------------------- LOAD FULL DATASET --------------------
    full_dataset = datasets.ImageFolder(config.DATA_DIR)

    targets = np.array(full_dataset.targets)

    # -------------------- STRATIFIED SPLIT --------------------
    train_indices, val_indices = train_test_split(
        np.arange(len(targets)),
        test_size=0.2,
        stratify=targets,
        random_state=42
    )

    train_dataset = Subset(
        datasets.ImageFolder(config.DATA_DIR, transform=transform_train),
        train_indices
    )

    val_dataset = Subset(
        datasets.ImageFolder(config.DATA_DIR, transform=transform_val),
        val_indices
    )

    # -------------------- DATALOADERS --------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    return train_loader, val_loader