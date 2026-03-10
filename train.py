from pyexpat import model

import torch
import torch.nn as nn
import timm
from tqdm import tqdm
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import config
from dataset import get_dataloaders

print("Using device:", config.DEVICE)

def train():

    train_loader, val_loader = get_dataloaders()

    # -------------------- MODEL --------------------
    model = timm.create_model(
        config.MODEL_NAME,
        pretrained=True,
        num_classes=config.NUM_CLASSES,
        drop_rate=0.3
    )
            
    model.to(config.DEVICE)

    # -------------------- CLASS WEIGHTS --------------------
    # Extract labels directly from dataset (faster)
    train_labels = train_loader.dataset.dataset.targets

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )

    class_weights = torch.tensor(class_weights, dtype=torch.float).to(config.DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.1
    )

    # -------------------- OPTIMIZER --------------------
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config.LR)
    # -------------------- LR SCHEDULER --------------------
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.EPOCHS
    )

    # -------------------- MIXED PRECISION --------------------
    scaler = torch.amp.GradScaler("cuda")

    best_f1 = 0
    patience = 7
    trigger_times = 0

    for epoch in range(config.EPOCHS):

        # ==================== TRAINING ====================
        model.train()
        total_loss = 0

        loop = tqdm(train_loader)

        for images, labels in loop:

            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            loop.set_description(f"Epoch [{epoch+1}/{config.EPOCHS}]")
            loop.set_postfix(loss=loss.item())

        scheduler.step()

        avg_train_loss = total_loss / len(train_loader)
        print(f"\nAverage Training Loss: {avg_train_loss:.4f}")

        # ==================== VALIDATION ====================
        model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(config.DEVICE)
                labels = labels.to(config.DEVICE)

                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        f1 = f1_score(all_labels, all_preds, average='macro')
        print(f"Validation Macro F1: {f1:.4f}")

        # ==================== EARLY STOPPING ====================
        if f1 > best_f1:

            best_f1 = f1
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)

            print("Model improved. Saved!\n")
            trigger_times = 0

        else:

            trigger_times += 1
            print(f"No improvement. Early stop counter: {trigger_times}/{patience}\n")

        if trigger_times >= patience:

            print("Early stopping triggered.")
            break

    print(f"\nBest Validation Macro F1: {best_f1:.4f}")


if __name__ == "__main__":
    train()