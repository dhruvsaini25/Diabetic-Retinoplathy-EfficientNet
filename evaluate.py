import torch
import timm
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from dataset import get_dataloaders
import config


def evaluate():

    _, val_loader = get_dataloaders()

    # Load model
    model = timm.create_model(
        config.MODEL_NAME,
        pretrained=False,
        num_classes=config.NUM_CLASSES
    )

    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH))
    model.to(config.DEVICE)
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

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")

    print("\nFinal Evaluation Results")
    print("-------------------------")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    evaluate()