import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# 确保可以导入 src 下的模块
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CUR_DIR)

from dataset import CriteoDataset
from models.wide_deep import WideDeep
from models.deepfm import DeepFM
from metrics import auc_score, logloss_score


def get_model(name, field_dims, num_dense, device):
    if name == "wide_deep":
        model = WideDeep(field_dims=field_dims, num_dense=num_dense)
    elif name == "deepfm":
        model = DeepFM(field_dims=field_dims, num_dense=num_dense)
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(device)


def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0.0
    for x_sparse, x_dense, y in loader:
        x_sparse = x_sparse.to(device)
        x_dense = x_dense.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        if scaler is not None:
            with torch.cuda.amp.autocast():
                preds = model(x_sparse, x_dense)
                loss = criterion(preds, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            preds = model(x_sparse, x_dense)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * y.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x_sparse, x_dense, y in loader:
            x_sparse = x_sparse.to(device)
            x_dense = x_dense.to(device)

            preds = model(x_sparse, x_dense)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(y.numpy().tolist())

    auc = auc_score(all_preds, all_labels)
    logloss = logloss_score(all_preds, all_labels)
    return auc, logloss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="../data/processed/train.csv")
    parser.add_argument("--model", type=str, default="deepfm", choices=["wide_deep", "deepfm"])
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    dataset = CriteoDataset(args.data_path)
    num_samples = len(dataset)
    val_size = int(num_samples * 0.2)
    train_size = num_samples - val_size

    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers
    )

    num_dense = len(dataset.dense_cols)
    field_dims = dataset.field_dims

    print("num_sparse:", len(dataset.sparse_cols))
    print("num_dense:", num_dense)
    print("field_dims:", field_dims)

    model = get_model(args.model, field_dims, num_dense, device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler() if (args.use_amp and device.type == "cuda") else None

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter("runs/wide_deep_deepfm")

    best_auc = 0.0
    os.makedirs("../experiments", exist_ok=True)


    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        auc, logloss = evaluate(model, val_loader, device)

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"TrainLoss={train_loss:.4f}  ValAUC={auc:.4f}  ValLogLoss={logloss:.4f}"
        )
        writer.add_scalar("Train/Loss", train_loss, epoch)
        writer.add_scalar("Val/AUC", auc, epoch)
        writer.add_scalar("Val/LogLoss", logloss, epoch)


        if auc > best_auc:
            best_auc = auc
            save_path = os.path.join("../experiments", f"best_{args.model}.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  >> New best AUC={best_auc:.4f}, model saved to {save_path}")

    print("Training finished. Best AUC:", best_auc)


if __name__ == "__main__":
    main()
