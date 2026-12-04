import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# --------------------------------------------------------
# Data transforms
# --------------------------------------------------------

mean = (0.4914, 0.4822, 0.4465)
std = (0.2023, 0.1994, 0.2010)

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# --------------------------------------------------------
# Datasets
# --------------------------------------------------------

train_dataset_augmented = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=train_transforms
)

train_dataset_clean = datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=val_test_transform
)

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=val_test_transform
)


# --------------------------------------------------------
# Train / validation split
# --------------------------------------------------------

train_size = 45000
val_size = 5000

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(train_dataset_augmented),
    generator=generator
).tolist()

train_indices = indices[:train_size]
val_indices = indices[train_size:]


train_dataset = Subset(
    train_dataset_augmented,
    train_indices
)

val_dataset = Subset(
    train_dataset_clean,
    val_indices
)


print(f"\nTraining samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples: {len(test_dataset)}")


# --------------------------------------------------------
# Data loaders
# --------------------------------------------------------

batch_size = 64

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


# --------------------------------------------------------
# Simple CNN model
# --------------------------------------------------------

class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            3,
            32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            32,
            64,
            kernel_size=3,
            padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.fc1 = nn.Linear(
            64 * 8 * 8,
            128
        )

        self.fc2 = nn.Linear(
            128,
            10
        )

    def forward(self, x):

        x = self.pool(
            nn.functional.relu(
                self.conv1(x)
            )
        )

        x = self.pool(
            nn.functional.relu(
                self.conv2(x)
            )
        )

        x = x.view(
            x.size(0),
            -1
        )

        x = nn.functional.relu(
            self.fc1(x)
        )

        x = self.fc2(x)

        return x


# --------------------------------------------------------
# Model setup
# --------------------------------------------------------

model = CNN()

num_epochs = 10

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)


# --------------------------------------------------------
# Loss and optimizer
# --------------------------------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.1
)


# --------------------------------------------------------
# Training
# --------------------------------------------------------

for epoch in range(num_epochs):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * images.size(0)
        )

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

    train_loss = running_loss / total

    train_accuracy = (
        100 * correct / total
    )


    # ----------------------------------------------------
    # Validation
    # ----------------------------------------------------

    model.eval()

    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            val_running_loss += (
                loss.item() * images.size(0)
            )

            _, predicted = torch.max(
                outputs,
                1
            )

            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()

    val_loss = (
        val_running_loss / val_total
    )

    val_accuracy = (
        100 * val_correct / val_total
    )


    # ----------------------------------------------------
    # Epoch results
    # ----------------------------------------------------

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )