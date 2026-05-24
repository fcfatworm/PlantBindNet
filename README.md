# PlantBindNet

**Grammar-informed deep learning framework for plant transcription factor-DNA binding prediction.**

PlantBindNet is a dual-branch neural network that integrates protein structural features and DNA shape parameters to predict transcription factor (TF)-DNA binding specificity. It identifies five recurrent DNA Recognition Grammar types in plants: AT-Grammar, GC-Grammar, Palindrome-Grammar, GATA-Grammar, and Hybrid-Grammar.

## Features

- **Grammar-aware prediction**: Incorporates DNA Recognition Grammar theory for improved binding prediction
- **Multi-feature integration**: Combines amino acid composition, dipeptide composition, k-mer features, and DNA shape parameters
- **Cross-species generalization**: Robust performance across diverse plant species
- **Interpretable attention**: Visualizes TF-DNA interaction patterns

## Installation

```bash
# Clone the repository
git clone https://github.com/fcfatworm/PlantBindNet.git
cd PlantBindNet

# Create conda environment
conda env create -f environment.yml
conda activate plantbindnet

# Or install with pip
pip install -r requirements.txt
```

## Quick Start

```python
from plantbindnet import PlantBindNet

# Load pretrained model
model = PlantBindNet.load_model('models/best_plantbindnet_v4.pt')

# Predict binding score
tf_features = ...  # Your TF feature vector (147 features)
motif_seq = "AACAGTTATG"  # DNA motif sequence
score = model.predict(tf_features, motif_seq)
```

## Project Structure

```
PlantBindNet/
├── model/                  # Model architecture
│   └── plantbindnet.py
├── training/               # Training scripts
│   └── train_v5.py
├── evaluation/             # Evaluation and analysis
│   ├── generalization_tests/
│   └── ablation_v5.py
├── models/                 # Pretrained model weights
│   └── best_plantbindnet_v4.pt
├── data/                   # Sample data
├── docs/                   # Documentation
│   └── model_architecture.md
├── README.md
├── requirements.txt
└── environment.yml
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn

See `requirements.txt` for full dependencies.

## Data and Code Availability

- Raw sequencing data: NCBI Gene Expression Omnibus (GSEXXXXX)
- Trained model weights: Zenodo (https://doi.org/10.5281/zenodo.XXXXXXX)
- Analysis scripts: This GitHub repository

## Citation

If you use PlantBindNet in your research, please cite:

```
Li Y, Li J, Zhang Y, Chao Y, Zhang T. (2026). Structural symmetry encodes 
DNA recognition grammar in plant transcription factors.
```

## License

This project is licensed under the terms of the license included in the repository.

## Contact

For questions and comments, please contact:
- Yuehui Chao (chaoyuehui@bjfu.edu.cn)
- Tiejun Zhang (tiejunzhang@126.com)
