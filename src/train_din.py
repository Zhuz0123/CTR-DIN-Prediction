import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CUR_DIR)

from dataset import CriteoDinDataset
from models.din import DIN
from metrics import auc_score, logloss_score


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for x_sparse, x_dense, hist_items, hist_len, y in loader:
        x_sparse = x_sparse.to(device)
        x_dense = x_dense.to(device)
        hist_items = hist_items.to(device)
        hist_len = hist_len.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x_sparse, x_dense, hist_items, hist_len)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x_sparse, x_dense, hist_items, hist_len, y in loader:
            x_sparse = x_sparse.to(device)
            x_dense = x_dense.to(device)
            hist_items = hist_items.to(device)
            hist_len = hist_len.to(device)

            logits = model(x_sparse, x_dense, hist_items, hist_len)
            # probs = torch.sigmoid(logits)
            probs = torch.sigmoid(torch.nan_to_num(logits))   # 防止 logits 里出现 NaN 后传染

            all_preds.extend(probs.cpu().numpy().tolist())
            all_labels.extend(y.numpy().tolist())

    auc = auc_score(all_preds, all_labels)
    logloss = logloss_score(all_preds, all_labels)
    return auc, logloss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="../data/processed/train.csv")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--max_hist_len", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ===== 构造带历史行为的 Dataset =====
    full_dataset = CriteoDinDataset(
        args.data_path,
        user_col="C2",
        item_col="C3",
        max_hist_len=args.max_hist_len,
    )

    num_samples = len(full_dataset)
    val_size = int(num_samples * 0.2)
    train_size = num_samples - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    num_dense = len(full_dataset.dense_cols)
    field_dims = full_dataset.field_dims
    item_field_index = full_dataset.item_index

    print("num_sparse:", len(full_dataset.sparse_cols))
    print("num_dense:", num_dense)
    print("field_dims:", field_dims)
    print("item_field_index (C3):", item_field_index)

    model = DIN(
        field_dims=field_dims,
        num_dense=num_dense,
        item_field_index=item_field_index,
        embed_dim=8,
        mlp_dims=(128, 64),
        dropout=0.2,
        max_hist_len=args.max_hist_len,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter("runs/din")

    best_auc = 0.0
    os.makedirs("../experiments", exist_ok=True)


    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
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
            save_path = os.path.join("../experiments", f"best_din.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  >> New best AUC={best_auc:.4f}, model saved to {save_path}")

    print("Training finished. Best AUC:", best_auc)


if __name__ == "__main__":
    main()
