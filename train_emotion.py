"""Facial expression classifier (FER2013), fine-tuned ResNet-18.
Expects:  data/train/<emotion>/*.jpg  and  data/test/<emotion>/*.jpg
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

EPOCHS, BATCH, SIZE = 25, 128, 112
norm = [T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
base = [T.Grayscale(3), T.Resize((SIZE, SIZE))]
train_tf = T.Compose(base + [T.RandomHorizontalFlip(), T.RandomAffine(10, (0.1, 0.1), (0.9, 1.1)),
                             T.ToTensor()] + norm)
eval_tf = T.Compose(base + [T.ToTensor()] + norm)

def run_eval(model, loader, device, n):
    """Return the confusion matrix (rows = true, columns = predicted)."""
    model.eval()
    cm = torch.zeros(n, n, dtype=torch.long)
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            for t, p in zip(y, pred):
                cm[t, p] += 1
    return cm

def balanced(cm):
    """Average per-class recall, so rare emotions count as much as common ones."""
    return (cm.diag() / cm.sum(1).clamp(min=1)).mean().item()

def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    full = datasets.ImageFolder("data/train", train_tf)
    clean = datasets.ImageFolder("data/train", eval_tf)
    test = datasets.ImageFolder("data/test", eval_tf)
    n = len(full.classes)

    order = torch.randperm(len(full)).tolist()
    cut = int(0.9 * len(full))
    kw = dict(batch_size=BATCH, num_workers=4, pin_memory=True)
    train_dl = DataLoader(Subset(full, order[:cut]), shuffle=True, **kw)
    val_dl = DataLoader(Subset(clean, order[cut:]), **kw)
    test_dl = DataLoader(test, **kw)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, n)
    model.to(device)

    counts = torch.bincount(torch.tensor(full.targets), minlength=n).float()
    weights = (counts.sum() / (n * counts)).sqrt().to(device)   # soften class imbalance
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, epochs=EPOCHS, steps_per_epoch=len(train_dl))

    best = 0.0
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        score = balanced(run_eval(model, val_dl, device, n))
        print(f"epoch {epoch+1}: loss {total/len(train_dl):.3f}  val balanced acc {score:.3f}")
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "classes": full.classes}, "emotion_cnn.pt")

    model.load_state_dict(torch.load("emotion_cnn.pt", map_location=device)["model"])
    cm = run_eval(model, test_dl, device, n)
    print(f"\ntest accuracy {cm.diag().sum().item()/cm.sum().item():.3f}  balanced {balanced(cm):.3f}")
    for i, name in enumerate(full.classes):
        print(f"{name:10} recall {cm[i, i].item()/max(1, cm[i].sum().item()):.2f}  {cm[i].tolist()}")

if __name__ == "__main__":
    main()
