import torch, torchvision
import torchvision.transforms as T
from torch.utils.data import random_split
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import TensorDataset
import numpy as np
import math

mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])


ds = load_dataset("uoft-cs/cifar10", split="train")
x = torch.tensor(np.stack([np.array(im) for im in ds["img"]]))
x = x.permute(0, 3, 1, 2).float() / 255
y = torch.tensor(ds["label"])
mean_t = torch.tensor(mean).view(1, 3, 1, 1)
std_t  = torch.tensor(std).view(1, 3, 1, 1)
x = (x - mean_t) / std_t

full_train = TensorDataset(x, y)
gen = torch.Generator().manual_seed(42)
train_set, val_set = random_split(full_train, [0.9, 0.1], generator=gen)
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
val_loader  = DataLoader(val_set,  batch_size=1000, shuffle=False)

class MLP(nn.Module):
    def __init__(self, dropout=0.0, batchnorm=False):
        super().__init__()
        layers = [nn.Flatten()]
        sizes = [3072, 256, 128]

        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i+1]))
            if batchnorm:
                layers.append(nn.BatchNorm1d(sizes[i+1]))
            layers.append(nn.ReLU())
            if dropout>0:
                layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(128, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

def evaluate(model, loader):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            total_loss += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss/n, correct/n

def train(model, opt, epochs, cosine=False):
    base_lr = opt.lr
    hist = {"train": [], "val": [], "val_acc": []}
    for ep in range(epochs):
        if cosine:
            opt.lr = 0.5 * base_lr * (1 + math.cos(math.pi * ep / epochs))
        model.train()
        run_loss, n = 0.0, 0
        for x, y in train_loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            n += len(y)
        vl, va = evaluate(model, val_loader)
        hist["train"].append(run_loss / n)
        hist["val"].append(vl)
        hist["val_acc"].append(va)
        print(f"epoch {ep+1}: train {run_loss/n:.3f}  val {vl:.3f}  acc {va:.3f}")
    return hist

class SGD:
    def __init__(self,params,lr,wd=0.0):
        self.params=list(params)
        self.lr=lr
        self.wd=wd

    def step(self):
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    continue
                g=p.grad+self.wd*p
                p-=self.lr*g

    def zero_grad(self):
        for p in self.params:
            p.grad=None

class SGDMomentum:
    def __init__(self,params,lr,beta=0.9,wd=0.0):
        self.params=list(params)
        self.lr=lr
        self.beta=beta
        self.v = [torch.zeros_like(p) for p in self.params]
        self.wd=wd

    def step(self):
        with torch.no_grad():
            for p,v in zip(self.params,self.v):
                if p.grad is None:
                    continue
                g=p.grad+self.wd*p
                v.mul_(self.beta).add_(g)
                p-=self.lr*v

    def zero_grad(self):
        for p in self.params:
            p.grad=None

class Adam:
    def __init__(self,params,lr,beta1=0.9,beta2=0.999,e=1e-8,wd=0.0):
        self.params=list(params)
        self.lr=lr
        self.beta1=beta1
        self.beta2=beta2
        self.t=0
        self.e=e
        self.v=[torch.zeros_like(p) for p in self.params]
        self.m=[torch.zeros_like(p) for p in self.params]
        self.wd=wd
    
    def step(self):
        self.t+=1
        with torch.no_grad():
            for p,v,m in zip(self.params,self.v,self.m):
                if p.grad is None:
                    continue
                g=p.grad+self.wd*p
                m.mul_(self.beta1).add_(g*(1-self.beta1))
                v.mul_(self.beta2).add_((1-self.beta2)*g*g)
                m_hat=m/(1-self.beta1**self.t)
                v_hat=v/(1-self.beta2**self.t)
                p-=self.lr*m_hat/(v_hat.sqrt()+self.e)

    def zero_grad(self):
        for p in self.params:
            p.grad=None

import matplotlib.pyplot as plt

def run(name, opt_cls, lr, epochs=2, seed=0, wd=0.0, dropout=0.0, batchnorm=False, cosine=False):
    torch.manual_seed(seed)
    model = MLP(dropout=dropout, batchnorm=batchnorm)
    opt = opt_cls(model.parameters(), lr=lr, wd=wd)
    print(f"--- {name} ---")
    return train(model, opt, epochs, cosine)

EPOCHS = 10
results = {}
results["SGD"]       = run("SGD", SGD, 0.01, EPOCHS)
results["Momentum"]  = run("Momentum", SGDMomentum, 0.01, EPOCHS)
results["Adam"]      = run("Adam", Adam, 1e-3, EPOCHS)
results["Adam+L2"]   = run("L2", Adam, 1e-3, EPOCHS, wd=5e-4)
results["Adam+Drop"] = run("Dropout", Adam, 1e-3, EPOCHS, dropout=0.3)
results["Adam+BN"]   = run("BN", Adam, 1e-3, EPOCHS, batchnorm=True)
results["Adam+Cos"]  = run("Cosine", Adam, 1e-3, EPOCHS, cosine=True)

base = results["Adam"]
print(f"{'run':<12}{'val loss':>10}{'val acc':>10}{'d loss':>10}{'d acc':>10}{'train loss':>12}")
for name, h in results.items():
    vl, va, tl = h["val"][-1], h["val_acc"][-1], h["train"][-1]
    print(f"{name:<12}{vl:>10.3f}{va:>10.3f}{vl-base['val'][-1]:>+10.3f}{va-base['val_acc'][-1]:>+10.3f}{tl:>12.3f}")

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, (name, h) in zip(axes.flat, results.items()):
    ax.plot(h["train"], label="train"); ax.plot(h["val"], label="val")
    ax.set_title(name); ax.set_xlabel("epoch"); ax.legend()
    axes.flat[-1].axis("off")
plt.tight_layout(); plt.savefig("results.png"); plt.close()