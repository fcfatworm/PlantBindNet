"""
Data loading and processing utilities for PlantBindNet.
"""
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset


# DNA encoding
DNA_ORDER = 'ATCG'
DNA_TO_IDX = {nt: i for i, nt in enumerate(DNA_ORDER)}


def encode_dna(seq, max_len=25):
    """Encode a DNA sequence as integer IDs.
    
    Args:
        seq (str): DNA sequence (A, T, C, G)
        max_len (int): Maximum length, pad with 0 if shorter
    
    Returns:
        torch.Tensor: Encoded sequence (max_len,)
    """
    ids = [DNA_TO_IDX.get(nt, 0) for nt in seq[:max_len]]
    ids += [0] * (max_len - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def load_clustered_data(csv_path):
    """
    Load the clustered TF-Motif dataset.
    
    Args:
        csv_path (str): Path to clustered_dataset.csv
    
    Returns:
        list: List of record dicts
        list: Feature column names
        dict: Unique motif_id -> motif_seq mapping
    """
    NON_FEATURE = {
        'method', 'motif_id', 'motif_seq', 'pwm_consensus',
        'species', 'species_group', 'tf_family', 'tf_name'
    }
    
    records = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(row)
    
    feature_cols = [c for c in records[0].keys() if c not in NON_FEATURE]
    
    unique_motifs = {}
    for r in records:
        mid = r['motif_id']
        if mid not in unique_motifs:
            unique_motifs[mid] = r['motif_seq']
    
    return records, feature_cols, unique_motifs


def get_feature_vector(row, feature_cols):
    """Extract pre-computed numeric features for a TF."""
    vec = []
    for c in feature_cols:
        v = row.get(c, '0')
        try:
            vec.append(float(v))
        except (ValueError, TypeError):
            vec.append(0.0)
    return np.array(vec, dtype=np.float32)


class TFMotifDataset(Dataset):
    """
    PyTorch Dataset for TF-Motif binding prediction.
    
    Args:
        pairs (list): List of TF-Motif record dicts
        feature_cols (list): Feature column names
        motif_seqs (dict): motif_id -> motif_seq mapping
        neg_ratio (int): Ratio of negative to positive samples
    """
    def __init__(self, pairs, feature_cols, motif_seqs, neg_ratio=3, seed=42):
        self.pairs = pairs
        self.feature_cols = feature_cols
        self.motif_seqs = motif_seqs
        self.neg_ratio = neg_ratio
        
        # Build positive samples
        self.positive = []
        for p in pairs:
            motif_id = p['motif_id']
            motif_seq = self.motif_seqs.get(motif_id, '')
            if motif_seq:
                self.positive.append(p)
        
        # Build negative samples
        motif_ids = list(motif_seqs.keys())
        pos_pairs = set((p['tf_name'], p['motif_id']) for p in self.positive)
        
        random.seed(seed)
        self.negative = []
        tf_names = list(set(p['tf_name'] for p in pairs))
        while len(self.negative) < len(self.positive) * neg_ratio:
            tf_name = random.choice(tf_names)
            motif_id = random.choice(motif_ids)
            if (tf_name, motif_id) not in pos_pairs:
                self.negative.append({'tf_name': tf_name, 'motif_id': motif_id})
        
        self.samples = self.positive + self.negative
        random.shuffle(self.samples)
        print(f"Dataset: {len(self.positive)} positive, {len(self.negative)} negative")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        record = self.samples[idx]
        motif_id = record['motif_id']
        motif_seq = self.motif_seqs.get(motif_id, '')
        motif_enc = encode_dna(motif_seq)
        
        feat_vec = get_feature_vector(record, self.feature_cols)
        feat_tensor = torch.tensor(feat_vec, dtype=torch.float32)
        
        label = torch.tensor(
            1.0 if idx < len(self.positive) else 0.0,
            dtype=torch.float32
        )
        return feat_tensor, motif_enc, label
