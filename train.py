import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import PreprocessedVideoDataset, collate_fn
from model import VideoTransformerClassifier
from tqdm import tqdm
import os
from torch.utils.data import Subset
import numpy as np
#from sklearn.metrics import classification_report, confusion_matrix
#import matplotlib.pyplot as plt


def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_acc = 0
    num_batches = 0

    with torch.no_grad():
        for batch_sequences, batch_labels in dataloader:
            batch_sequences = batch_sequences.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(batch_sequences)
            loss = criterion(outputs, batch_labels)

            total_loss += loss.item()

            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct = (preds == batch_labels).sum().item()
            batch_acc = correct / batch_labels.size(0)
            total_acc += batch_acc
            num_batches += 1

    return total_loss / num_batches, total_acc / num_batches

def main():
    preprocessed_root = "/content/drive/MyDrive/isfcr2/preprocessed_features"
    num_epochs = 10
    batch_size = 8
    learning_rate = 7.5e-5
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    full_dataset = PreprocessedVideoDataset(preprocessed_root)
    print(f"Full dataset loaded with {len(full_dataset)} samples")


    subset_dataset = Subset(full_dataset, list(range(45)))


    train_size = int(0.80 * len(subset_dataset))
    val_size = len(subset_dataset) - train_size
    train_dataset, val_dataset = random_split(subset_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(40))


    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )

    model = VideoTransformerClassifier(
        input_dim=2048,
        num_heads=8,
        num_layers=2,
        hidden_dim=1024,
        dropout=0.05
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)




    best_val_acc = 0
    checkpoint_dir = "/content/drive/MyDrive/isfcr2/checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        total_acc = 0
        num_batches = 0

        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_sequences, batch_labels in pbar:
            batch_sequences = batch_sequences.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            outputs = model(batch_sequences)
            loss = criterion(outputs, batch_labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()

            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct = (preds == batch_labels).sum().item()
            batch_acc = correct / batch_labels.size(0)
            total_acc += batch_acc

            num_batches += 1
            pbar.set_postfix({'Loss': f'{loss.item():.4f}', 'Acc': f'{batch_acc:.2f}'})

        avg_train_loss = total_loss / num_batches
        avg_train_acc = total_acc / num_batches

        val_loss, val_acc = evaluate_model(model, val_dataloader, criterion, device)

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{num_epochs}")
        print(f"Train - Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 50)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = os.path.join(checkpoint_dir, "best_video_transformer.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'val_loss': val_loss,
            }, model_path)

    print(f"Training completed. Validation accuracy: {best_val_acc:.4f}")

if __name__ == '__main__':
    main()
