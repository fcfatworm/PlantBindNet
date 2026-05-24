"""
PlantBindNet model architecture.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PlantBindNetV5(nn.Module):
    """
    Feature-based TF-Motif model: MLP on TF features + CNN on motif sequence + Cross-attention.
    
    Args:
        n_features (int): Number of pre-computed TF features (default: 147)
        n_dna (int): Number of DNA nucleotides (default: 4 for ATCG)
        dna_max_len (int): Maximum motif length (default: 25)
        feat_hidden (int): Hidden dimension for TF feature MLP (default: 256)
        dna_hidden (int): Hidden dimension for DNA CNN (default: 128)
        dropout (float): Dropout rate (default: 0.3)
    """
    def __init__(self, n_features=147, n_dna=4, dna_max_len=25,
                 feat_hidden=256, dna_hidden=128, dropout=0.3):
        super().__init__()
        self.n_features = n_features
        self.dna_max_len = dna_max_len
        
        # TF feature encoder: MLP on pre-computed features
        self.feat_encoder = nn.Sequential(
            nn.Linear(n_features, feat_hidden),
            nn.ReLU(),
            nn.BatchNorm1d(feat_hidden),
            nn.Dropout(dropout),
            nn.Linear(feat_hidden, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
        )
        
        # DNA motif encoder: CNN on one-hot motif sequence
        self.dna_conv = nn.Sequential(
            nn.Conv1d(n_dna, dna_hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(dna_hidden),
            nn.Conv1d(dna_hidden, dna_hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(dna_max_len)
        )
        
        # Cross-attention: TF features attend to DNA sequence
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=128, num_heads=4, dropout=dropout, batch_first=True
        )
        # Project DNA to 128-dim for attention
        self.dna_proj = nn.Linear(dna_hidden, 128)
        
        # Fusion + prediction head
        # 128 (TF feat) + 128 (TF attended) + 128*dna_max_len (DNA) = 4224
        self.fusion = nn.Sequential(
            nn.Linear(128 + 128 + dna_hidden * dna_max_len, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # PWM prediction head
        self.pwm_head = nn.Linear(128, dna_max_len * n_dna)
    
    def forward(self, tf_features, dna_seq, return_attention=False):
        """
        Forward pass.
        
        Args:
            tf_features (torch.Tensor): TF feature tensor (batch_size, n_features)
            dna_seq (torch.Tensor): DNA sequence IDs (batch_size, dna_max_len)
            return_attention (bool): Whether to return attention weights
        
        Returns:
            binding_score: Predicted binding score (batch_size,)
            pwm_logits: Predicted PWM logits (batch_size, dna_max_len * n_dna)
            attn_weights (optional): Cross-attention weights
        """
        B = tf_features.size(0)
        
        # TF feature encoding
        tf_enc = self.feat_encoder(tf_features)  # (B, 128)
        
        # DNA encoding
        dna_onehot = F.one_hot(dna_seq, num_classes=4).float()  # (B, L_dna, 4)
        dna_feat = self.dna_conv(dna_onehot.transpose(1, 2))  # (B, dna_hidden, L)
        dna_pooled = dna_feat.view(B, -1)  # (B, dna_hidden * dna_max_len)
        
        # Cross-attention: TF features attend to DNA
        tf_seq = tf_enc.unsqueeze(1)  # (B, 1, 128)
        dna_seq_emb = self.dna_proj(dna_feat.transpose(1, 2))  # (B, L, 128)
        attn_out, attn_weights = self.cross_attention(
            tf_seq, dna_seq_emb, dna_seq_emb
        )
        attn_out = attn_out.squeeze(1)  # (B, 128)
        
        # Fuse: TF features + attended features + DNA features
        combined = torch.cat([tf_enc, attn_out, dna_pooled], dim=1)
        binding_score = self.fusion(combined)
        
        # PWM prediction
        pwm_logits = self.pwm_head(tf_enc)  # (B, dna_max_len * 4)
        
        if return_attention:
            return binding_score.squeeze(-1), pwm_logits, attn_weights
        return binding_score.squeeze(-1), pwm_logits


def load_model(model_path, n_features=147, device=None):
    """
    Load a pretrained PlantBindNet model.
    
    Args:
        model_path (str): Path to model weights (.pt file)
        n_features (int): Number of features
        device (torch.device): Device to load model on
    
    Returns:
        PlantBindNetV5: Loaded model in eval mode
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = PlantBindNetV5(n_features=n_features)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
