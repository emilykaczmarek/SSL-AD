import argparse
import os
import sys
import csv
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from model import TOV_Model
from downstream_dataloader import make_dataset

# --- Logging ---
def log_metrics_to_csv(filepath, epoch, metrics: dict):
    file_exists = os.path.isfile(filepath)
    with open(filepath, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch"] + list(metrics.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow({"epoch": epoch, **metrics})

# --- Collator ---
class EvalOnlyCollator:
    def __init__(self, pad=False, pad_to=4):
        self.pad = pad
        self.pad_to = pad_to

    def __call__(self, batch):
        batch_tensor, batch_task, batch_time = [], [], []
        for sample in batch:
            img = torch.stack(sample["MRI"]) if isinstance(sample["MRI"], list) else sample["MRI"]
            label = sample['label']

            if self.pad:
                pad_size = self.pad_to - img.shape[0]
                if pad_size > 0:
                    padding = torch.zeros((pad_size,) + img.shape[1:], dtype=img.dtype, device=img.device)
                    img = torch.cat([img, padding], dim=0)

            batch_tensor.append(img)
            batch_task.append(label)
            batch_time.append(sample['time'])

        batch_tensor = torch.stack(batch_tensor)
        batch_task = torch.tensor(batch_task).unsqueeze(1)
        if batch_time[0] is not None:
            batch_time = torch.tensor(batch_time).unsqueeze(1)
                
        return batch_tensor, batch_task, batch_time

# --- Argparse ---
parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, required=True)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--epochs', type=int, default=300)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--trial', type=int, default=0)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--out_dir', type=str, required=True)
parser.add_argument('--ssl_checkpoint', type=str, required=True,
                    help='Absolute path to the SSL pretraining checkpoint (e.g. ./checkpoints/tov/latest.pth).')
parser.add_argument('--train_csv', type=str, required=True)
parser.add_argument('--val_csv', type=str, required=True)
parser.add_argument('--test_csv', type=str, required=True)
parser.add_argument('--num_images', type=int, default=1)
parser.add_argument('--time_cond', action='store_true')
parser.add_argument('--num_classes', type=int, default=2)
parser.add_argument('--img_padding', type=int, default=4)
args = parser.parse_args()

random.seed(args.trial)
np.random.seed(args.trial)
torch.manual_seed(args.trial)

ssl_checkpoint_path = args.ssl_checkpoint
suffix = (
    f"{args.trial}/task_{args.task}_lr{args.lr}_epochs{args.epochs}"
    f"_classes{args.num_classes}_imgs{args.num_images}_time{args.time_cond}"
)
args.out_dir = os.path.join(args.out_dir, suffix)
os.makedirs(args.out_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Model Init ---
model = TOV_Model(classifier_output=1, num_scans=4).to(device)
start_epoch = 0
best_val_metric = 0.0

# Check if fine-tuning already started; if not, load best model from pre-training
if not os.path.exists(os.path.join(args.out_dir, "latest_model.pth")):
    print("Model loaded from SSL pre-training")
    ckpt = torch.load(ssl_checkpoint_path, map_location=device)
    state_dict = ckpt['model_state_dict']
    clean_state_dict = {k.replace('module.', ''): v for k,v in state_dict.items()}
    model.load_state_dict(clean_state_dict)

# If two images, add time conditioning between them. If three, add time conditioning for each gap between images
if args.time_cond:
    feature_dim = 257 if args.num_images == 2 else 258
else:
    feature_dim = 256

# If one image, initialize downstream classifier; else use the one from pre-training
if args.num_images == 1:
    model.classifier = nn.Sequential(
        nn.Linear(model.backbone.feature_dim, 256),
        nn.ReLU(),
        nn.Linear(feature_dim, args.num_classes)
    ).to(device)
else:
    model.classifier[2] = nn.Linear(feature_dim, args.num_classes).to(device)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

# If fine-tuning already started, load model and resume 
latest_path = os.path.join(args.out_dir, "latest_model.pth")
if os.path.exists(latest_path):
    print("Model loaded from previous run")
    checkpoint = torch.load(latest_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_metric = checkpoint.get('best_val_metric')

if args.num_classes == 1:
    criterion = nn.BCEWithLogitsLoss()
else:
    criterion = nn.CrossEntropyLoss()

pad_to = args.img_padding
collator = EvalOnlyCollator(pad=(args.num_images > 1), pad_to=pad_to)
train_dataset, val_dataset, test_dataset = make_dataset(
    args.train_csv, args.val_csv, args.test_csv,
    num_scans=args.num_images, time_cond=args.time_cond, seed=args.trial,
)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True,pin_memory=True, persistent_workers=False, collate_fn=collator)
val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False,pin_memory=True, persistent_workers=False, collate_fn=collator)
test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False,pin_memory=True, persistent_workers=False, collate_fn=collator)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_preds, all_targets = [], []
    total_loss = 0.0
    total = 0

    for batch in tqdm(loader, desc="Evaluating"):
        x, task_labels, time_labels = batch
        x, y = x.to(device), task_labels.to(device)

        if args.time_cond:
            time_labels = time_labels.to(device)

        with torch.cuda.amp.autocast():
            if args.num_images == 1:
                concat = model.backbone(x)
            else:
                feats = [model.backbone(x[:, i].unsqueeze(1)) for i in range(pad_to)]
                concat = torch.cat(feats, dim=1)

            x = model.classifier[0](concat) 
            x = model.classifier[1](x) 

            if args.time_cond:
                time_value = time_labels.view(time_labels.shape[0], -1) 
                x = torch.cat([x, time_value], dim=1)

            out = model.classifier[2](x)   
            if args.num_classes == 1:
                out = out.view(-1)
                y = y.view(-1).float()
            else:
                y = y.view(-1).long()
            loss = criterion(out, y)

        all_preds.extend(out.detach().cpu().numpy())
        all_targets.extend(y.detach().cpu().numpy())
        total_loss += loss.item() * x.size(0)
        total += x.size(0)

    avg_loss = total_loss / total
    return all_preds, all_targets, avg_loss


# --- Training ---
csv_path = os.path.join(args.out_dir, "metrics.csv")
scaler = torch.cuda.amp.GradScaler()

for epoch in range(start_epoch, args.epochs):
    print(f"\nEpoch {epoch+1}/{args.epochs}")

    # --- Training ---
    model.train()
    total_loss, total = 0.0, 0
    train_preds, train_targets = [], []

    for batch in tqdm(train_loader, desc="Training"):
        x, task_labels, time_labels = batch
        x, y = x.to(device), task_labels.to(device)
        if args.time_cond:
            time_labels = time_labels.to(device)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            if args.num_images == 1:
                concat = model.backbone(x)
            else:
                feats = [model.backbone(x[:, i].unsqueeze(1)) for i in range(pad_to)]
                concat = torch.cat(feats, dim=1)
            x = model.classifier[0](concat)  # FC
            x = model.classifier[1](x)       # ReLU

            if args.time_cond:
                time_value = time_labels.view(time_labels.shape[0], -1) 
                x = torch.cat([x, time_value], dim=1)  # (B, 257)

            out = model.classifier[2](x)  
            if args.num_classes == 1:
                out = out.view(-1)
                y = y.view(-1).float()
            else:
                y = y.view(-1).long()
            loss = criterion(out, y)
            pred_vals = out.detach().cpu().numpy()
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


        total_loss += loss.item() * x.size(0)
        total += x.size(0)

        train_preds.extend(pred_vals)
        train_targets.extend(y.detach().cpu().numpy())

    train_loss = total_loss / total

    # --- Validation & Test ---
    val_preds, val_targets, val_loss = evaluate(model, val_loader)
    test_preds, test_targets, test_loss = evaluate(model, test_loader)

    if args.num_classes == 1:
        train_auc = roc_auc_score(train_targets, torch.sigmoid(torch.tensor(train_preds)).numpy())
        val_auc   = roc_auc_score(val_targets,   torch.sigmoid(torch.tensor(val_preds)).numpy())
        test_auc  = roc_auc_score(test_targets,  torch.sigmoid(torch.tensor(test_preds)).numpy())
    else:
        train_auc = roc_auc_score(
            np.asarray(train_targets),
            F.softmax(torch.tensor(train_preds), dim=1).numpy(),
            multi_class="ovr", average="macro"
            )
        val_auc = roc_auc_score(
            np.asarray(val_targets),
            F.softmax(torch.tensor(val_preds), dim=1).numpy(),
            multi_class="ovr", average="macro"
            )
        test_auc = roc_auc_score(
            np.asarray(test_targets),
            F.softmax(torch.tensor(test_preds), dim=1).numpy(),
            multi_class="ovr", average="macro"
            )


    all_metrics = {
        "train_loss": train_loss, "train_auc": train_auc,
        "val_loss": val_loss,     "val_auc": val_auc,
        "test_loss": test_loss,   "test_auc": test_auc,
    }
    current_val = val_auc

    # --- Save best model ---
    if current_val > best_val_metric:
        best_val_metric = current_val
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_metric': best_val_metric,
        }, os.path.join(args.out_dir, "best_model.pth"))

    torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_metric': best_val_metric,
        }, os.path.join(args.out_dir, "latest_model.pth"))

    # --- Log all metrics ---
    log_metrics_to_csv(csv_path, epoch + 1, all_metrics)
