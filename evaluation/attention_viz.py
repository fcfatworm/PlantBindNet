#!/usr/bin/env python3
"""
V5 Attention Visualization - Extract and visualize cross-attention weights
"""
import os, json, random, numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib as mpl
from torch.utils.data import Dataset, DataLoader

# ─── Paths ─────────────────────────────────────────────────
OUT_DIR = 'H:/TF_Motif_Project/05_deep_learning'
MODEL_DIR = 'H:/TF_Motif_Project/04_models'
DATA_DIR = 'H:/TF_Motif_Project/03_data'
EMBED_DIR = 'H:/TF_Motif_Project/05_outputs/cross_attention_v1'
FIGURE_DIR = 'H:/TF_Motif_Project/05_outputs/attention_visualization'
os.makedirs(FIGURE_DIR, exist_ok=True)

device = torch.device('cpu')

# ─── Load embeddings ──────────────────────────────────────
tf_embeddings = np.load(os.path.join(EMBED_DIR, 'tf_embeddings_cache.npy'))
with open(os.path.join(EMBED_DIR, 'tf_embeddings_idx.json')) as f:
    tf_embedding_idx = json.load(f)

# ─── Load training data ────────────────────────────────────
import pandas as pd
df = pd.read_csv(f'{DATA_DIR}/training_data_v3.csv')

# ─── DNA encoding ─────────────────────────────────────────
MAX_MOTIF_LEN = 25
DNA_ORDER = 'ATCG'
DNA_TO_IDX = {nt: i for i, nt in enumerate(DNA_ORDER)}

def encode_motif(motif_str, max_len=MAX_MOTIF_LEN):
    ids = [DNA_TO_IDX.get(nt, 0) for nt in motif_str[:max_len]]
    ids += [0] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)

# ─── V5 Model (copy class def, no training) ───────────────
class PlantBindNetV5(nn.Module):
    def __init__(self, tf_embed_dim=320, motif_embed_dim=128, n_heads=4, dropout=0.3, max_motif_len=25):
        super().__init__()
        self.max_motif_len = max_motif_len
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
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.pwm_head = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, max_motif_len * 4))
        self.dropout = nn.Dropout(dropout)
    def forward(self, tf_embed, motif_seq, return_attention=False):
        B = tf_embed.size(0)
        L = self.max_motif_len
        tf_h = self.tf_proj(tf_embed)
        x = F.relu(self.motif_bn1(self.motif_conv1(motif_seq)))
        x = F.relu(self.motif_bn2(self.motif_conv2(x)))
        motif_h = x.mean(dim=2)
        motif_pos = x.permute(0, 2, 1)
        q1 = self.tf_to_q(tf_h).unsqueeze(1)
        kv1 = self.dna_to_kv(motif_pos)
        k1, v1 = kv1.chunk(2, dim=-1)
        attn_tf2dna, weights_tf2dna = self.cross_attn_tf2dna(q1, k1, v1)
        attn_tf2dna = attn_tf2dna.squeeze(1)
        tf_attended = self.norm_tf2dna(tf_h + attn_tf2dna)
        q2 = self.dna_to_q2(motif_pos)
        kv2 = self.tf_to_kv2(tf_h)
        k2, v2 = kv2.chunk(2, dim=-1)
        k2 = k2.unsqueeze(1)
        v2 = v2.unsqueeze(1)
        attn_dna2tf, weights_dna2tf = self.cross_attn_dna2tf(q2, k2, v2)
        dna_attended = attn_dna2tf.mean(dim=1)
        dna_attended = self.norm_dna2tf(motif_h + dna_attended)
        combined = torch.cat([tf_h, tf_attended, dna_attended], dim=1)
        binding_score = self.fusion(combined).squeeze(-1)
        pwm_logits = self.pwm_head(tf_h)
        if return_attention:
            return binding_score, pwm_logits, weights_tf2dna
        return binding_score, pwm_logits

model = PlantBindNetV5().to(device)
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'plantbindnet_v5.pt'), map_location=device, weights_only=True))
model.eval()
print("V5 model loaded!")

# ─── Dataset ───────────────────────────────────────────────
class SimpleDataset(Dataset):
    def __init__(self, samples, tf_embedding_idx, tf_embeddings):
        self.samples = samples
        self.tf_embedding_idx = tf_embedding_idx
        self.tf_embeddings = tf_embeddings
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        s = self.samples[idx]
        emb_idx = self.tf_embedding_idx[s['tf_name']]
        tf_emb = torch.from_numpy(self.tf_embeddings[emb_idx]).float()
        motif_oh = F.one_hot(encode_motif(s['motif']), num_classes=4).float().permute(1, 0)
        return tf_emb, motif_oh, torch.tensor(s['label'], dtype=torch.float32), s['tf_name'], s['motif']

# ─── Build test samples ────────────────────────────────────
random.seed(42)
positive = []
for _, row in df.iterrows():
    if row['TF_Name'] not in tf_embedding_idx:
        continue
    positive.append({'tf_name': row['TF_Name'], 'motif': row['Motif'], 'label': 1})

# Select diverse examples
selected = []
tf_families = {'bHLH': [], 'MYB': [], 'bZIP': [], 'WRKY': [], 'NAC': [], 'HD-ZIP': []}
for i, p in enumerate(positive):
    name = p['tf_name'].upper()
    for fam in tf_families:
        if fam in name and len(tf_families[fam]) < 3:
            tf_families[fam].append(i)
            break

for fam in tf_families:
    selected.extend(tf_families[fam][:2])

# Add some random negatives
negatives = [i for i in range(len(positive)) if i not in set(selected)]
random.shuffle(negatives)
selected.extend(negatives[:5])

test_samples = [positive[i] for i in selected[:10]]
test_loader = DataLoader(SimpleDataset(test_samples, tf_embedding_idx, tf_embeddings), batch_size=10, shuffle=False)



# attn shape: (B, 1, L) where B=batch, 1=TF query, L=DNA keys
# But we only got 1 batch. Let's check if we need to process separately.
BATCH_SIZE = 10
all_attn = []
all_preds = []

model.eval()
with torch.no_grad():
    for bi in range(0, len(test_samples), BATCH_SIZE):
        batch_samples = test_samples[bi:bi+BATCH_SIZE]
        batch_tf = []
        batch_motif = []
        for s in batch_samples:
            emb_idx = tf_embedding_idx[s['tf_name']]
            batch_tf.append(torch.from_numpy(tf_embeddings[emb_idx]).float())
            batch_motif.append(F.one_hot(encode_motif(s['motif']), num_classes=4).float().permute(1, 0))
        
        tf_batch = torch.stack(batch_tf).to(device)
        motif_batch = torch.stack(batch_motif).to(device)
        
        _, _, attn_weights = model(tf_batch, motif_batch, return_attention=True)
        preds, _, _ = model(tf_batch, motif_batch, return_attention=True)
        preds = torch.sigmoid(preds).cpu().numpy()
        
        # attn_weights: (B, 1, L) for TF→DNA
        all_attn.append(attn_weights.cpu().numpy())
        all_preds.extend(preds)

all_attn = np.concatenate(all_attn, axis=0)  # (N, 1, L)
print(f"Combined attention shape: {all_attn.shape}")

# ─── Visualize ─────────────────────────────────────────────
mpl.rcParams['font.family'] = 'DejaVu Sans'

# Create figure: 2 rows x 3 cols
n_samples = min(6, len(test_samples))
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx in range(n_samples):
    ax = axes[idx]
    sample = test_samples[idx]
    motif = sample['motif']
    L = min(len(motif), 15)
    pred = all_preds[idx]
    
    # Attention: (N, 1, L) - TF (1 query) attending to DNA (L keys)
    attn_sample = all_attn[idx, 0, :L]  # (L,)
    
    # Reshape to square matrix for visualization: outer product
    attn_2d = np.outer(attn_sample, attn_sample)
    
    im = ax.imshow(attn_2d, cmap='Blues', aspect='auto', vmin=0)
    ax.set_xticks(range(min(L, 15)))
    ax.set_yticks(range(min(L, 15)))
    tick_labels = list(motif[:min(L, 15)])
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_xlabel('DNA positions')
    ax.set_ylabel('TF attention score')
    ax.set_title(f'{sample["tf_name"]}\nMotif: {motif}\nP(binding)={pred:.3f}', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8, label='Attn score')
    
    # Labels
    ax.set_xticks(range(L))
    ax.set_yticks(range(L))
    ax.set_xticklabels(list(motif), fontsize=8)
    ax.set_yticklabels(list(motif), fontsize=8)
    ax.set_xlabel('DNA positions')
    ax.set_ylabel('DNA positions')
    ax.set_title(f'{sample["tf_name"]}\nMotif: {motif}\nP(binding)={pred:.3f}', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8)

# Second row: second set of examples
for idx in range(3):
    ax = axes[3 + idx]
    sample_idx = 6 + idx
    if sample_idx >= len(test_samples):
        sample_idx = idx
    sample = test_samples[sample_idx]
    motif = sample['motif']
    L = min(len(motif), 15)
    pred = all_preds[sample_idx]
    
    attn_sample = all_attn[sample_idx, 0, :L]
    attn_2d = np.outer(attn_sample, attn_sample)
    
    im = ax.imshow(attn_2d, cmap='Reds', aspect='auto', vmin=0)
    ax.set_xticks(range(L))
    ax.set_yticks(range(L))
    tick_labels = list(motif[:L])
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_xlabel('DNA positions')
    ax.set_ylabel('TF attention score')
    ax.set_title(f'{sample["tf_name"]}\nMotif: {motif}\nP(binding)={pred:.3f}', fontsize=9)
    plt.colorbar(im, ax=ax, shrink=0.8, label='Attn score')

plt.suptitle('V5 Cross-Attention Weights: TF→DNA Attention Patterns', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'attention_heatmaps.png'), dpi=150, bbox_inches='tight')
plt.savefig(os.path.join(FIGURE_DIR, 'attention_heatmaps.pdf'), bbox_inches='tight')
print(f"Saved: {FIGURE_DIR}/attention_heatmaps.png")

# ─── Create a summary figure ──────────────────────────────
# Show TF→DNA attention for 4 representative examples
fig2, axes2 = plt.subplots(1, 4, figsize=(16, 4))
selected_indices = [0, 1, 2, 5]  # Diverse examples

for i, idx in enumerate(selected_indices):
    ax = axes2[i]
    sample = test_samples[idx]
    motif = sample['motif']
    L = min(len(motif), 15)
    pred = all_preds[idx]
    
    attn_sample = all_attn[idx, 0, :L]
    attn_2d = np.outer(attn_sample, attn_sample)
    
    im = ax.imshow(attn_2d, cmap='YlOrRd', aspect='auto', vmin=0)
    ax.set_xticks(range(L))
    ax.set_yticks(range(L))
    tick_labels = list(motif[:L])
    ax.set_xticklabels(tick_labels, fontsize=7)
    ax.set_yticklabels(tick_labels, fontsize=7)
    ax.set_title(f'{sample["tf_name"]}\n{motif}\nP={pred:.3f}', fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.9)

plt.suptitle('PlantBindNet V5: TF→DNA Cross-Attention Patterns', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'attention_summary.png'), dpi=200, bbox_inches='tight')
plt.savefig(os.path.join(FIGURE_DIR, 'attention_summary.pdf'), bbox_inches='tight')
print(f"Saved: {FIGURE_DIR}/attention_summary.png")

# ─── Print summary ──────────────────────────────────────────
print("\n=== ATTENTION VISUALIZATION COMPLETE ===")
print(f"Files saved to: {FIGURE_DIR}/")
print("\nSample predictions:")
for i, s in enumerate(test_samples[:6]):
    print(f"  {s['tf_name']:20s} {s['motif']:15s} P={all_preds[i]:.4f}")
