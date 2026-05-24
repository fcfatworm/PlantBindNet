#!/usr/bin/env python3
"""
PlantBindNet v5 Training Script.

Usage:
    python training/train.py --data /path/to/clustered_dataset.csv --output models/
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

from plantbindnet import PlantBindNetV5, TFMotifDataset, load_clustered_data


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load data
    print(f"Loading data from {args.data}...")
    records, feature_cols, unique_motifs = load_clustered_data(args.data)
    print(f"  Records: {len(records)}, Features: {len(feature_cols)}, Motifs: {len(unique_motifs)}")
    
    # Build dataset
    dataset = TFMotifDataset(records, feature_cols, unique_motifs, 
                              neg_ratio=args.neg_ratio, seed=args.seed)
    
    # Split: 70/15/15
    n = len(dataset)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_ds, val_ds, test_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val, n - n_train - n_val]
    )
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Build model
    n_features = len(feature_cols)
    model = PlantBindNetV5(n_features=n_features).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    
    # Training setup
    pos_weight = torch.tensor([args.neg_ratio]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_auc = 0
    best_state = None
    
    print(f"Starting training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            tf_feat, dna, label = [x.to(device) for x in batch]
            optimizer.zero_grad()
            pred, _ = model(tf_feat, dna)
            loss = criterion(pred, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        scheduler.step()
        
        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                tf_feat, dna, label = [x.to(device) for x in batch]
                pred, _ = model(tf_feat, dna)
                all_preds.extend(torch.sigmoid(pred).cpu().numpy())
                all_labels.extend(label.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        auc = roc_auc_score(all_labels, all_preds)
        acc = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
        
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {total_loss/len(train_loader):.4f} "
                  f"| Val AUC: {auc:.4f} | Acc: {acc:.4f}")
    
    # Load best model
    if best_state:
        model.load_state_dict(best_state)
    
    # Save model
    os.makedirs(args.output, exist_ok=True)
    model_path = os.path.join(args.output, 'best_plantbindnet.pt')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path} (Best Val AUC: {best_auc:.4f})")
    
    # Test evaluation
    print("Evaluating on test set...")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            tf_feat, dna, label = [x.to(device) for x in batch]
            pred, _ = model(tf_feat, dna)
            all_preds.extend(torch.sigmoid(pred).cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_auc = roc_auc_score(all_labels, all_preds)
    test_acc = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
    
    results = {
        'test_auc': float(test_auc),
        'test_accuracy': float(test_acc),
        'best_val_auc': float(best_auc),
        'n_features': n_features,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
    }
    
    results_path = os.path.join(args.output, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Test AUC: {test_auc:.4f}, Test Acc: {test_acc:.4f}")
    print(f"Results saved to {results_path}")
    
    return model, results


def main():
    parser = argparse.ArgumentParser(description='Train PlantBindNet')
    parser.add_argument('--data', type=str, 
                        default='data/clustered_dataset.csv',
                        help='Path to clustered TF-Motif dataset')
    parser.add_argument('--output', type=str, 
                        default='models/',
                        help='Output directory for model weights')
    parser.add_argument('--epochs', type=int, default=60,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--wd', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--neg_ratio', type=int, default=3,
                        help='Negative sampling ratio')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()
    
    train(args)


if __name__ == '__main__':
    main()
