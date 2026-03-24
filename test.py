import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import ShrinkNet


def get_test_loader(data_dir, batch_size):
    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    test_dataset = datasets.STL10(
        root=data_dir,
        split="test",
        download=True,
        transform=test_transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    return test_loader


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    return accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=64)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader = get_test_loader(args.data_dir, args.batch_size)

    model = ShrinkNet(num_classes=10).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    accuracy = evaluate(model, test_loader, device)
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()