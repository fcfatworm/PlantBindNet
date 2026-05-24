#!/usr/bin/env python3
"""
PlantBindNet V5 - Ablation Study
Tests contribution of each component:
  V5_base       : Full V5 (bidirectional + PWM + residual + label_smoothing + warmup)
  -Bidirectional : Remove DNA→TF attention, keep only TF→DNA
  -PWM_head      : Remove PWM auxiliary task
  -Residual      : Remove residual connections in cross-attention
  -LabelSmooth   : Remove label smoothing (ε=0 vs ε=0.1)
  -Warmup        : Remove warmup, use pure cosine annealing
  -Attention     : Remove cross-attention, use simple concat fusion
"""
import os, sys, csv, time, json, random, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

# ─── Paths ─────────────────────────────────────────────────
OUT_DIR = 'H:/TF_Motif_Project/05_deep_learning'
MODEL_DIR = 'H:/TF_Motif_Project/04_models'
DATA_DIR = 'H:/TF_Motif_Project/03_data'
EMBED_DIR = 'H:/TF_Motif_Project/05_outputs/cross_attention_v1'
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}", flush=True)

# ─── Load ESM2 Embeddings ─────────────────────────────────
EMBED_CACHE = os.path.join(EMBED_DIR, 'tf_embeddings_cache.npy')
EMBED_IDX_CACHE = os.path.join(EMBED_DIR, 'tf_embeddings_idx.json')

print("Loading cached ESM2 embeddings...", flush=True)
tf_embeddings = np.load(EMBED_CACHE)
with open(EMBED_IDX_CACHE) as f:
    tf_embedding_idx = json.load(f)
print(f"Loaded {len(tf_embedding_idx)} cached TF embeddings, shape: {tf_embeddings.shape}", flush=True)

# ─── Load Training Data ────────────────────────────────────
print("Loading training data...", flush=True)
df = pd.read_csv(f'{DATA_DIR}/training_data_v3.csv')
print(f"Total records: {len(df)}", flush=True)

def simplify_species(s):
    s = str(s)
    if 'Arabidopsis' in s or '拟南芥' in s: return 'Arabidopsis'
    elif 'Medicago' in s or '蒺藜苜蓿' in s: return 'Medicago'
    elif 'Glycine' in s or '大豆' in s: return 'Glycine'
    elif 'Oryza' in s or '水稻' in s: return 'Rice'
    elif 'Zea' in s or '玉米' in s: return 'Maize'
    elif 'Triticum' in s or '小麦' in s: return 'Wheat'
    elif 'Lotus' in s: return 'Lotus'
    else: return 'Other'

df['Species_Simple'] = df['Species'].apply(simplify_species)

# ─── DNA Encoding ───────────────────────────────────────────
MAX_MOTIF_LEN = 25
DNA_ORDER = 'ATCG'
DNA_TO_IDX = {nt: i for i, nt in enumerate(DNA_ORDER)}

def encode_dna(seq, max_len=MAX_MOTIF_LEN):
    ids = [DNA_TO_IDX.get(nt, 0) for nt in seq[:max_len]]
    ids += [0] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)

def encode_motif(motif_str, max_len=MAX_MOTIF_LEN):
    ids = encode_dna(motif_str, max_len)
    return F.one_hot(ids, num_classes=4).float().permute(1, 0)

# ─── Dataset ────────────────────────────────────────────────
class CrossAttentionDataset(Dataset):
    def __init__(self, samples, tf_embedding_idx, tf_embeddings, max_motif_len=MAX_MOTIF_LEN):
        self.samples = samples
        self.tf_embedding_idx = tf_embedding_idx
        self.tf_embeddings = tf_embeddings
        self.max_motif_len = max_motif_len
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        tf_name = sample['tf_name']
        motif = sample['motif']
        label = sample['label']
        species = sample['species']
        family = sample['family']
        
        emb_idx = self.tf_embedding_idx[tf_name]
        tf_emb = torch.from_numpy(self.tf_embeddings[emb_idx]).float()
        motif_oh = encode_motif(motif, self.max_motif_len)
        
        return tf_emb, motif_oh, torch.tensor(label, dtype=torch.float32), species, family, tf_name


def build_samples(df, tf_embedding_idx, neg_ratio=3, seed=42):
    random.seed(seed)
    positive = []
    for _, row in df.iterrows():
        tf_name = row['TF_Name']
        if tf_name not in tf_embedding_idx:
            continue
        positive.append({
            'tf_name': tf_name,
            'motif': row['Motif'],
            'label': 1,
            'species': row['Species_Simple'],
            'family': 'Other'
        })
    
    motif_ids = list(df['Motif'].unique())
    tf_names = list(set(p['tf_name'] for p in positive))
    pos_pairs = set((p['tf_name'], p['motif']) for p in positive)
    
    negative = []
    attempts = 0
    while len(negative) < len(positive) * neg_ratio and attempts < len(positive) * neg_ratio * 10:
        attempts += 1
        tf_name = random.choice(tf_names)
        motif = random.choice(motif_ids)
        if (tf_name, motif) not in pos_pairs:
            negative.append({
                'tf_name': tf_name,
                'motif': motif,
                'label': 0,
                'species': 'Other',
                'family': 'Other'
            })
            pos_pairs.add((tf_name, motif))
    
    all_samples = positive + negative
    random.shuffle(all_samples)
    print(f"Built {len(positive)} positive, {len(negative)} negative = {len(all_samples)} total", flush=True)
    return all_samples


def make_loader(samples, batch_size=128, shuffle=True):
    ds = CrossAttentionDataset(samples, tf_embedding_idx, tf_embeddings)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ════════════════════════════════════════════════════════════
# Model Variants
# ════════════════════════════════════════════════════════════

class V5Base(nn.Module):
    """Full V5: Bidirectional + PWM head + Residual + LabelSmooth(0.1)"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = True
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        self.tf_to_q = nn.Linear(128, 128)
        self.dna_to_kv = nn.Linear(128, 256)
        self.cross_attn_tf2dna = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_tf2dna = nn.LayerNorm(128)
        
        self.dna_to_q2 = nn.Linear(128, 128)
        self.tf_to_kv2 = nn.Linear(128, 256)
        self.cross_attn_dna2tf = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_dna2tf = nn.LayerNorm(128)
        
        self.fusion = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, max_motif_len * 4))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)
        motif_pos = x.permute(0, 2, 1)
        
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, _ = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(tf_h + attn_tf2dna)
        
        q2 = self.dna_to_q2(motif_pos)
        kv2 = self.tf_to_kv2(tf_h)
        k2, v2 = kv2.chunk(2, dim=-1)
        k2, v2 = k2.unsqueeze(1), v2.unsqueeze(1)
        attn_dna2tf, _ = self.cross_attn_dna2tf(q2, k2, v2)
        dna_attended = attn_dna2tf.mean(dim=1)
        dna_attended = self.norm_dna2tf(motif_h + dna_attended)
        
        combined = torch.cat([tf_h, tf_attended, dna_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h) if self.has_pwm else None
        return binding_score, pwm_logits


class V5NoBidirectional(nn.Module):
    """V5 without DNA→TF attention (unidirectional TF→DNA only)"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = True
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        self.tf_to_q = nn.Linear(128, 128)
        self.dna_to_kv = nn.Linear(128, 256)
        self.cross_attn_tf2dna = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_tf2dna = nn.LayerNorm(128)
        
        # Fusion: 2×128 = 256 (no DNA→TF path)
        self.fusion = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, max_motif_len * 4))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_pos = x.permute(0, 2, 1)
        
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, _ = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(tf_h + attn_tf2dna)
        
        combined = torch.cat([tf_h, tf_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h) if self.has_pwm else None
        return binding_score, pwm_logits


class V5NoPWM(nn.Module):
    """V5 without PWM auxiliary task"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = False
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        self.tf_to_q = nn.Linear(128, 128)
        self.dna_to_kv = nn.Linear(128, 256)
        self.cross_attn_tf2dna = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_tf2dna = nn.LayerNorm(128)
        
        self.dna_to_q2 = nn.Linear(128, 128)
        self.tf_to_kv2 = nn.Linear(128, 256)
        self.cross_attn_dna2tf = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_dna2tf = nn.LayerNorm(128)
        
        self.fusion = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)
        motif_pos = x.permute(0, 2, 1)
        
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, _ = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(tf_h + attn_tf2dna)
        
        q2 = self.dna_to_q2(motif_pos)
        kv2 = self.tf_to_kv2(tf_h)
        k2, v2 = kv2.chunk(2, dim=-1)
        k2, v2 = k2.unsqueeze(1), v2.unsqueeze(1)
        attn_dna2tf, _ = self.cross_attn_dna2tf(q2, k2, v2)
        dna_attended = attn_dna2tf.mean(dim=1)
        dna_attended = self.norm_dna2tf(motif_h + dna_attended)
        
        combined = torch.cat([tf_h, tf_attended, dna_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        return binding_score, None


class V5NoResidual(nn.Module):
    """V5 without residual connections in cross-attention"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = True
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        self.tf_to_q = nn.Linear(128, 128)
        self.dna_to_kv = nn.Linear(128, 256)
        self.cross_attn_tf2dna = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_tf2dna = nn.LayerNorm(128)
        
        self.dna_to_q2 = nn.Linear(128, 128)
        self.tf_to_kv2 = nn.Linear(128, 256)
        self.cross_attn_dna2tf = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_dna2tf = nn.LayerNorm(128)
        
        self.fusion = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, max_motif_len * 4))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)
        motif_pos = x.permute(0, 2, 1)
        
        # TF→DNA without residual
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, _ = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(attn_tf2dna)  # NO residual
        
        # DNA→TF without residual
        q2 = self.dna_to_q2(motif_pos)
        kv2 = self.tf_to_kv2(tf_h)
        k2, v2 = kv2.chunk(2, dim=-1)
        k2, v2 = k2.unsqueeze(1), v2.unsqueeze(1)
        attn_dna2tf, _ = self.cross_attn_dna2tf(q2, k2, v2)
        dna_attended = attn_dna2tf.mean(dim=1)
        dna_attended = self.norm_dna2tf(dna_attended)  # NO residual
        
        combined = torch.cat([tf_h, tf_attended, dna_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h) if self.has_pwm else None
        return binding_score, pwm_logits


class V5NoLabelSmooth(nn.Module):
    """V5 without label smoothing (epsilon=0)"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = True
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        self.tf_to_q = nn.Linear(128, 128)
        self.dna_to_kv = nn.Linear(128, 256)
        self.cross_attn_tf2dna = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_tf2dna = nn.LayerNorm(128)
        
        self.dna_to_q2 = nn.Linear(128, 128)
        self.tf_to_kv2 = nn.Linear(128, 256)
        self.cross_attn_dna2tf = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm_dna2tf = nn.LayerNorm(128)
        
        self.fusion = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, max_motif_len * 4))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)
        motif_pos = x.permute(0, 2, 1)
        
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, _ = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(tf_h + attn_tf2dna)
        
        q2 = self.dna_to_q2(motif_pos)
        kv2 = self.tf_to_kv2(tf_h)
        k2, v2 = kv2.chunk(2, dim=-1)
        k2, v2 = k2.unsqueeze(1), v2.unsqueeze(1)
        attn_dna2tf, _ = self.cross_attn_dna2tf(q2, k2, v2)
        dna_attended = attn_dna2tf.mean(dim=1)
        dna_attended = self.norm_dna2tf(motif_h + dna_attended)
        
        combined = torch.cat([tf_h, tf_attended, dna_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h) if self.has_pwm else None
        return binding_score, pwm_logits


class V5NoAttention(nn.Module):
    """V5 without cross-attention (simple concat fusion)"""
    def __init__(self, tf_embed_dim=320, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
        self.has_pwm = True
        
        self.tf_proj = nn.Sequential(
            nn.Linear(tf_embed_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout))
        self.motif_conv1 = nn.Conv1d(4, 64, kernel_size=5, padding=2)
        self.motif_bn1 = nn.BatchNorm1d(64)
        self.motif_conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.motif_bn2 = nn.BatchNorm1d(128)
        
        # Simple concat fusion: [tf_h, motif_h] = 256
        self.fusion = nn.Sequential(
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, max_motif_len * 4))
    
    def forward(self, tf_embed, motif_seq):
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)  # [B, 128]
        
        # Simple concat: no attention
        combined = torch.cat([tf_h, motif_h], dim=1)  # 256-dim
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h) if self.has_pwm else None
        return binding_score, pwm_logits


# ════════════════════════════════════════════════════════════
# Training and Evaluation
# ════════════════════════════════════════════════════════════

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for tf_emb, motif_oh, label, *_, in loader:
            tf_emb = tf_emb.to(device)
            motif_oh = motif_oh.to(device)
            pred, _ = model(tf_emb, motif_oh)
            preds.extend(torch.sigmoid(pred).cpu().numpy())
            labels.extend(label.numpy())
    preds, labels = np.array(preds), np.array(labels)
    if len(set(labels)) < 2:
        return 0.0, 0.0
    return roc_auc_score(labels, preds), average_precision_score(labels, preds)


def train_experiment(name, model_cls, use_label_smooth=True, use_warmup=True,
                     pos_weight=3.0, epochs=20, pwm_weight=0.1):
    """Train a single ablation experiment."""
    print(f"\n{'='*60}", flush=True)
    print(f"Experiment: {name}", flush=True)
    print(f"{'='*60}", flush=True)
    
    # Build fresh samples (same seed for all experiments)
    all_samples = build_samples(df, tf_embedding_idx, neg_ratio=3, seed=42)
    n = len(all_samples)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train+n_val]
    test_samples = all_samples[n_train+n_val:]
    
    train_loader = make_loader(train_samples, batch_size=128, shuffle=True)
    val_loader = make_loader(val_samples, batch_size=256, shuffle=False)
    test_loader = make_loader(test_samples, batch_size=256, shuffle=False)
    
    # Model
    model = model_cls().to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    
    # Loss
    if use_label_smooth:
        # Label smoothing BCE: smooth targets
        smoothing = 0.1
        def bce_loss(pred, target):
            target = target * (1 - smoothing) + 0.5 * smoothing
            return F.binary_cross_entropy_with_logits(pred, target)
    else:
        # No label smoothing
        def bce_loss(pred, target):
            return F.binary_cross_entropy_with_logits(pred, target)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # Scheduler
    warmup_epochs = 5 if use_warmup else 0
    if use_warmup:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_auc = 0
    best_state = None
    start_time = time.time()
    
    for epoch in range(epochs):
        # Warmup LR
        if epoch < warmup_epochs:
            lr = 1e-4 + (1e-3 - 1e-4) * epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = lr
        
        model.train()
        total_loss = 0
        n_batches = 0
        
        for tf_emb, motif_oh, label, *_, in train_loader:
            tf_emb = tf_emb.to(device)
            motif_oh = motif_oh.to(device)
            label = label.to(device)
            
            optimizer.zero_grad()
            pred, pwm_logits = model(tf_emb, motif_oh)
            
            loss = bce_loss(pred, label)
            
            # PWM auxiliary loss
            if model.has_pwm and pwm_logits is not None:
                B = label.size(0)
                L = 25
                motif_oh_flat = motif_oh.permute(0, 2, 1).reshape(B, L * 4)
                pwm_loss = F.binary_cross_entropy_with_logits(pwm_logits, motif_oh_flat)
                total_loss_batch = loss + pwm_weight * pwm_loss
            else:
                total_loss_batch = loss
            
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        if epoch >= warmup_epochs:
            scheduler.step()
        
        val_auc, val_ap = evaluate(model, val_loader)
        train_loss = total_loss / n_batches
        lr = optimizer.param_groups[0]['lr']
        
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        
        if (epoch+1) % 5 == 0 or epoch == 0:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch+1:2d} | Loss: {train_loss:.4f} | Val AUC: {val_auc:.4f} | "
                  f"Val AP: {val_ap:.4f} | LR: {lr:.6f} | Time: {elapsed:.0f}s", flush=True)
    
    elapsed_total = time.time() - start_time
    
    # Load best and evaluate on test
    if best_state:
        model.load_state_dict(best_state)
    
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for tf_emb, motif_oh, label, *_, in test_loader:
            tf_emb = tf_emb.to(device)
            motif_oh = motif_oh.to(device)
            pred, _ = model(tf_emb, motif_oh)
            all_preds.extend(torch.sigmoid(pred).cpu().numpy())
            all_labels.extend(label.numpy())
    
    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    test_auc = roc_auc_score(all_labels, all_preds)
    test_acc = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
    test_f1 = f1_score(all_labels, (all_preds > 0.5).astype(int))
    test_prec = precision_score(all_labels, (all_preds > 0.5).astype(int))
    test_rec = recall_score(all_labels, (all_preds > 0.5).astype(int))
    test_cm = confusion_matrix(all_labels, (all_preds > 0.5).astype(int))
    
    print(f"\n  >>> {name} Results:", flush=True)
    print(f"      Best Val AUC: {best_auc:.4f}", flush=True)
    print(f"      Test AUC: {test_auc:.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f}", flush=True)
    print(f"      Precision: {test_prec:.4f} | Recall: {test_rec:.4f}", flush=True)
    print(f"      Training time: {elapsed_total:.0f}s", flush=True)
    
    return {
        'name': name,
        'best_val_auc': float(best_auc),
        'test_auc': float(test_auc),
        'test_accuracy': float(test_acc),
        'test_f1': float(test_f1),
        'test_precision': float(test_prec),
        'test_recall': float(test_rec),
        'confusion_matrix': test_cm.tolist(),
        'training_time_seconds': elapsed_total,
        'epochs': epochs
    }


# ════════════════════════════════════════════════════════════
# Main Ablation Study
# ════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*70, flush=True)
    print("PlantBindNet V5 - Ablation Study", flush=True)
    print("="*70, flush=True)
    
    # Build dataset once (shared across experiments with same seed)
    print("\n=== Building samples ===", flush=True)
    all_samples = build_samples(df, tf_embedding_idx, neg_ratio=3, seed=42)
    n = len(all_samples)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:n_train+n_val]
    test_samples = all_samples[n_train+n_val:]
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}, Test: {len(test_samples)}", flush=True)
    
    train_loader = make_loader(train_samples, batch_size=128, shuffle=True)
    val_loader = make_loader(val_samples, batch_size=256, shuffle=False)
    test_loader = make_loader(test_samples, batch_size=256, shuffle=False)
    
    EPOCHS = 20
    
    # Define experiments
    experiments = [
        # name, model_cls, use_label_smooth, use_warmup, pos_weight, epochs, pwm_weight
        ('V5_base',        V5Base,            True,  True,  3.0, EPOCHS, 0.1),
        ('-Bidirectional',  V5NoBidirectional, True,  True,  3.0, EPOCHS, 0.1),
        ('-PWM_head',       V5NoPWM,           True,  True,  3.0, EPOCHS, 0.0),  # pwm_weight=0 means no PWM loss
        ('-Residual',      V5NoResidual,       True,  True,  3.0, EPOCHS, 0.1),
        ('-LabelSmooth',   V5NoLabelSmooth,    False, True,  3.0, EPOCHS, 0.1),
        ('-Warmup',        V5Base,             True,  False, 3.0, EPOCHS, 0.1),
        ('-Attention',     V5NoAttention,      True,  True,  3.0, EPOCHS, 0.1),
    ]

    results = []
    for exp_name, model_cls, use_ls, use_wu, pw, ep, pwm_w in experiments:
        r = train_experiment(exp_name, model_cls, use_ls, use_wu, pw, ep, pwm_w)
        results.append(r)

    out_file = os.path.join(OUT_DIR, 'ablation_results.json')
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Results saved to {out_file}')

    print()
    print('='*80)
    print('Ablation Study Summary')
    print('='*80)
    hdr = f'{"Experiment":<18} {"Val AUC":>10} {"Test AUC":>10} {"Test Acc":>10} {"Test F1":>10} {"dVal AUC":>10}'
    print(hdr)
    print('-'*80)
    base_val = results[0]['best_val_auc']
    for r in results:
        delta_val = r['best_val_auc'] - base_val
        line = f"{r['name']:<18} {r['best_val_auc']:>10.4f} {r['test_auc']:>10.4f} {r['test_accuracy']:>10.4f} {r['test_f1']:>10.4f} {delta_val:>+10.4f}"
        print(line)
    print('-'*80)
    print()
    print('='*80)
    print('Component Contribution (Val AUC drop when removed)')
    print('='*80)
    contributions = {}
    for r in results[1:]:
        drop = base_val - r['best_val_auc']
        contributions[r['name']] = drop
    for name, drop in sorted(contributions.items(), key=lambda x: x[1], reverse=True):
        print(f'  {name:<18}: drop = {drop:+.4f}')
    print()
    print('=== Ablation Study Complete ===')
