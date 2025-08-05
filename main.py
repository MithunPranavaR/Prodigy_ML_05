from src.data_loader import load_data
from src.train_model import train
from src.evaluate_model import evaluate
import torch

def main():
    print("\n🍽️ Starting Food Recognition and Calorie Estimation Pipeline...\n")

    # Load dataset
    train_loader, val_loader, class_to_idx = load_data()

    # Train model
    model = train(train_loader, val_loader, class_to_idx)

    # Evaluate model
    evaluate(model, val_loader, class_to_idx)

if __name__ == "__main__":
    main()
