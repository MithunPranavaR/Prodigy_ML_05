import torch
from src.calorie_map import estimate_calories

def evaluate(model, val_loader, class_to_idx, device='cuda' if torch.cuda.is_available() else 'cpu'):
    model.eval()
    correct = 0
    total = 0
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            # Print one sample calorie prediction
            sample_class = idx_to_class[preds[0].item()]
            print(f"🥗 Predicted food: {sample_class}, Estimated calories: {estimate_calories(sample_class)} kcal")

    print(f"\n✅ Accuracy: {100 * correct / total:.2f}%")
