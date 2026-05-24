# PlantBindNet v5 Architecture

## Model Components
1. **TF Feature Encoder (MLP)**
   - Input: 147 pre-computed features (AAC, DPC, k-mers, thermodynamic)
   - Hidden: 256 -> BatchNorm -> ReLU -> Dropout
   - Output: 128-dim TF representation
   
2. **DNA Motif Encoder (CNN)**
   - Input: One-hot encoded motif DNA sequence (max 25bp)
   - Conv1D (128 channels, kernel=3) -> BN -> ReLU
   - Conv1D (128 channels, kernel=5) -> AdaptiveMaxPool
   - Output: 128*25 = 3200-dim DNA representation
   
3. **Cross-Attention Module**
   - 4-head attention: TF features attend to DNA sequence
   - DNA projected to 128-dim for attention compatibility
   
4. **Fusion + Prediction Heads**
   - Concatenate TF(128) + Attended(128) + DNA(3200) = 3456 dims
   - FC 3456->256->64->1 for binding score
   - FC 128->100 for PWM prediction

## Training
- Dataset: TF-Motif pairs (70/15/15 split)
- Negative sampling: 3:1 ratio
- Optimizer: AdamW (lr=1e-3, weight_decay=0.01)
- Scheduler: CosineAnnealing (60 epochs)
- Early stopping by validation AUC
