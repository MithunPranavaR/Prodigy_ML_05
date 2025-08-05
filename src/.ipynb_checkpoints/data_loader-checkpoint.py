import torchvision.transforms as transforms
from torchvision.datasets import Food101
from torch.utils.data import DataLoader, random_split

def load_data(batch_size=32, data_dir="data"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = Food101(root=data_dir, download=True, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    class_to_idx = dataset.class_to_idx

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    return train_loader, val_loader, class_to_idx
