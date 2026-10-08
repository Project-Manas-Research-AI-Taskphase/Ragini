import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn

torch.manual_seed(0)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_data = datasets.MNIST("data", train=True,  download=True, transform=transform)
test_data  = datasets.MNIST("data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=1000, shuffle=False)

images, labels = next(iter(train_loader))

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10), 
)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    for images, labels in train_loader:
        logits = model(images) 
        loss = loss_fn(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(epoch, loss.item())

model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
print("Test Accuracy:", correct / len(test_data))

'''
Output
0 0.028220506384968758
1 0.015648022294044495
2 0.005664368625730276
3 0.002612809417769313
4 0.020468726754188538
5 0.00014398574421647936
6 0.0030307748820632696
7 0.004883830435574055
8 0.006407479755580425
9 0.01699950359761715
Test Accuracy: 0.9804
'''