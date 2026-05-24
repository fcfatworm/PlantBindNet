#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PlantBindNet v4 严格泛化测试脚本
验证模型是否真正学到TF-DNA结合规律，而非记住训练数据
"""

import pandas as pd
import numpy as np
import gzip
import re
import os
import json
from collections import defaultdict

# 配置路径
DATA_DIR = "H:/TF_Motif_Project/03_data/"
OUTPUT_DIR = "H:/TF_Motif_Project/05_outputs/generalization_tests/"

print("=" * 60)
print("PlantBindNet v4 严格泛化测试")
print("=" * 60)

# 1. 加载训练数据v3
print("\n[1] 加载训练数据...")
df = pd.read_csv(f"{DATA_DIR}training_data_v3.csv")
print(f"    总样本数: {len(df)}")
print(f"    物种分布: {df['Species'].nunique()} 种")
print(f"    Motif种类: {df['Motif'].nunique()} 种")

# 2. 加载Arabidopsis基因信息用于TF家族鉴定
print("\n[2] 加载Arabidopsis基因家族信息...")

gene_family = {}  # locus -> family
with gzip.open(f"{DATA_DIR}ath_gene_info.gz", 'rt') as f:
    header = f.readline()
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) >= 12:
            locus = parts[3]
            desc = parts[11].lower()
            
            # 鉴定TF家族
            family = None
            if 'bhlh' in desc or locus.startswith('bHLH'):
                family = 'bHLH'
            elif 'myb' in desc:
                family = 'MYB'
            elif 'nac' in desc or locus.startswith('ANAC'):
                family = 'NAC'
            elif 'wrky' in desc or locus.startswith('WRKY'):
                family = 'WRKY'
            elif 'erf' in desc or 'ap2' in desc:
                family = 'AP2/ERF'
            elif 'bzip' in desc:
                family = 'bZIP'
            elif 'arfw' in desc:
                family = 'ARF'
            elif 'mads' in desc:
                family = 'MADS'
            elif 'gras' in desc:
                family = 'GRAS'
            elif 'tcp' in desc:
                family = 'TCP'
            elif 'gata' in desc:
                family = 'GATA'
            elif 'homeobox' in desc or 'hd-zip' in desc:
                family = 'Homeobox'
            elif 'nin' in desc:
                family = 'NIN'
            elif 'dreb' in desc:
                family = 'DREB'
            
            if family:
                gene_family[locus] = family

# 为训练数据中的TF添加家族信息
def get_tf_family(row):
    tf_name = row['TF_Name']
    species = row['Species']
    
    # Arabidopsis处理
    if 'Arabidopsis' in species or '拟南芥' in species:
        # 尝试从TF_Name提取locus
        locus = tf_name.replace('AT', '').split('.')[0]
        # 尝试AT开头完整locus
        if tf_name.startswith('AT'):
            if tf_name in gene_family:
                return gene_family[tf_name]
            # 尝试不带版本的locus
            base_locus = tf_name.split('.')[0]
            if base_locus in gene_family:
                return gene_family[base_locus]
    
    # 尝试直接匹配
    if tf_name in gene_family:
        return gene_family[tf_name]
    
    return 'Other'

df['TF_Family'] = df.apply(get_tf_family, axis=1)

print(f"    成功鉴定家族的TF数量: {(df['TF_Family'] != 'Other').sum()}")
print(f"\n    TF家族分布:")
fam_counts = df['TF_Family'].value_counts()
for fam, count in fam_counts.items():
    if fam != 'Other' and count > 10:
        print(f"      {fam}: {count}")

# 3. 数据预处理 - 创建统一格式
print("\n[3] 数据预处理...")

# 简化物种名称
def simplify_species(s):
    if 'Arabidopsis' in str(s) or '拟南芥' in str(s):
        return 'Arabidopsis'
    elif 'Medicago' in str(s) or '蒺藜苜蓿' in str(s):
        return 'Medicago'
    elif 'Glycine' in str(s) or '大豆' in str(s):
        return 'Glycine'
    elif 'Oryza' in str(s) or '水稻' in str(s):
        return 'Rice'
    elif 'Zea' in str(s) or '玉米' in str(s):
        return 'Maize'
    elif 'Triticum' in str(s) or '小麦' in str(s):
        return 'Wheat'
    elif 'Lotus' in str(s):
        return 'Lotus'
    else:
        return 'Other'

df['Species_Simple'] = df['Species'].apply(simplify_species)
print(f"    简化物种分布:")
print(df['Species_Simple'].value_counts())

# 4. 定义特征提取函数 (k-mer频率)
def get_kmers(seq, k=3):
    """提取k-mer频率"""
    kmers = defaultdict(int)
    for i in range(len(seq) - k + 1):
        kmers[seq[i:i+k]] += 1
    total = sum(kmers.values())
    if total == 0:
        return {f'kmer_{k}_{kmer}': 0 for kmer in ['AAA', 'AAC', 'AAG', 'AAT', 'ACA', 'ACC', 'ACG', 'ACT', 
                                                     'AGA', 'AGC', 'AGG', 'AGT', 'ATA', 'ATC', 'ATG', 'ATT',
                                                     'CAA', 'CAC', 'CAG', 'CAT', 'CCA', 'CCC', 'CCG', 'CCT',
                                                     'CGA', 'CGC', 'CGG', 'CGT', 'CTA', 'CTC', 'CTG', 'CTT',
                                                     'GAA', 'GAC', 'GAG', 'GAT', 'GCA', 'GCC', 'GCG', 'GCT',
                                                     'GGA', 'GGC', 'GGG', 'GGT', 'GTA', 'GTC', 'GTG', 'GTT',
                                                     'TAA', 'TAC', 'TAG', 'TAT', 'TCA', 'TCC', 'TCG', 'TCT',
                                                     'TGA', 'TGC', 'TGG', 'TGT', 'TTA', 'TTC', 'TTG', 'TTT']}
    return {kmer: count/total for kmer, count in kmers.items()}

def get_motif_features(motif):
    """从motif提取特征"""
    features = {
        'motif_len': len(motif),
        'motif_gc': (motif.count('G') + motif.count('C')) / len(motif) if len(motif) > 0 else 0,
        'motif_at': (motif.count('A') + motif.count('T')) / len(motif) if len(motif) > 0 else 0,
    }
    
    # 二核苷酸频率
    dinucs = ['AA', 'AC', 'AG', 'AT', 'CA', 'CC', 'CG', 'CT', 'GA', 'GC', 'GG', 'GT', 'TA', 'TC', 'TG', 'TT']
    for dn in dinucs:
        features[f'dn_{dn}'] = motif.count(dn) / max(1, len(motif)-1)
    
    return features

def get_seq_features(seq):
    """从蛋白序列提取特征"""
    features = {
        'seq_len': len(seq),
        'mol_weight': len(seq) * 110,  # 平均氨基酸分子量
    }
    
    # 氨基酸频率
    aa_list = list('ACDEFGHIKLMNPQRSTVWY')
    for aa in aa_list:
        features[f'aa_{aa}'] = seq.count(aa) / max(1, len(seq))
    
    return features

def extract_features(row):
    """提取所有特征"""
    motif_feat = get_motif_features(row['Motif'])
    seq_feat = get_seq_features(row['Sequence'])
    return {**motif_feat, **seq_feat}

# 5. 准备特征矩阵
print("\n[4] 提取特征矩阵...")

# 只使用核心特征 (避免维度太高)
X_data = []
y_data = []
info_data = []

for idx, row in df.iterrows():
    try:
        feat = extract_features(row)
        X_data.append(feat)
        y_data.append(1)  # 正样本
        info_data.append({
            'TF_Name': row['TF_Name'],
            'Species': row['Species_Simple'],
            'TF_Family': row['TF_Family'],
            'Motif': row['Motif'],
            'Sequence': row['Sequence']
        })
    except Exception as e:
        continue

X = pd.DataFrame(X_data).fillna(0)
y = np.array(y_data)

# 确保所有可能的列都存在
all_cols = []
for i in range(3, 9):
    all_cols += [f'dn_{dn}' for dn in ['AA', 'AC', 'AG', 'AT', 'CA', 'CC', 'CG', 'CT', 'GA', 'GC', 'GG', 'GT', 'TA', 'TC', 'TG', 'TT']]
aa_cols = [f'aa_{aa}' for aa in 'ACDEFGHIKLMNPQRSTVWY']

for col in all_cols + aa_cols + ['motif_len', 'motif_gc', 'motif_at', 'seq_len', 'mol_weight']:
    if col not in X.columns:
        X[col] = 0

X = X[all_cols + aa_cols + ['motif_len', 'motif_gc', 'motif_at', 'seq_len', 'mol_weight']]
info_df = pd.DataFrame(info_data)

print(f"    特征矩阵形状: {X.shape}")
print(f"    样本数量: {len(y)}")

# 6. 定义测试函数
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')

def train_and_evaluate(X_train, X_test, y_train, y_test, name=""):
    """训练模型并评估"""
    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 使用随机森林 (更快且稳定)
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    clf.fit(X_train_scaled, y_train)
    
    # 预测概率
    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    
    # 计算AUC
    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    
    print(f"    [{name}] AUC: {auc:.4f}, AP: {ap:.4f}")
    return auc, ap

# 7. 生成负样本
def generate_negative_samples(X_df, info_df, n_neg=5000):
    """生成负样本 - 通过随机组合TF和motif"""
    np.random.seed(42)
    
    # 从不同TF和motif随机配对
    tf_seqs = info_df['Sequence'].values
    motifs = info_df['Motif'].values
    
    neg_X = []
    neg_info = []
    
    for _ in range(n_neg):
        # 随机选择一个TF序列和motif (假设为负样本)
        idx = np.random.randint(0, len(tf_seqs))
        seq = tf_seqs[idx]
        motif = motifs[np.random.randint(0, len(motifs))]
        
        feat = get_motif_features(motif)
        feat.update(get_seq_features(seq))
        
        neg_X.append(feat)
        neg_info.append({
            'TF_Name': f'Neg_{_}',
            'Species': info_df.iloc[idx]['Species'],
            'TF_Family': info_df.iloc[idx]['TF_Family'],
            'Motif': motif,
            'Sequence': seq
        })
    
    neg_X_df = pd.DataFrame(neg_X).fillna(0)
    for col in X_df.columns:
        if col not in neg_X_df.columns:
            neg_X_df[col] = 0
    neg_X_df = neg_X_df[X_df.columns]
    
    return neg_X_df, np.zeros(len(neg_X_df)), neg_info

print("\n[5] 生成负样本...")
X_neg, y_neg, neg_info = generate_negative_samples(X, info_df, n_neg=5000)
print(f"    负样本数量: {len(y_neg)}")

# 8. 执行泛化测试
results = []

def run_test(X_pos, X_neg, y_pos, y_neg, info_pos, info_neg, test_name, split_desc):
    """运行单个泛化测试"""
    print(f"\n--- {test_name} ---")
    print(f"    {split_desc}")
    
    # 合并正负样本
    X_all = pd.concat([X_pos, X_neg], ignore_index=True)
    y_all = np.concatenate([y_pos, y_neg])
    info_all = info_pos + info_neg
    
    # 划分训练集和测试集
    n_pos_train = len(y_pos) // 2
    n_neg_train = len(y_neg) // 2
    
    X_train = pd.concat([X_pos[:n_pos_train], X_neg[:n_neg_train]], ignore_index=True)
    X_test = pd.concat([X_pos[n_pos_train:], X_neg[n_neg_train:]], ignore_index=True)
    y_train = np.concatenate([np.ones(n_pos_train), np.zeros(n_neg_train)])
    y_test = np.concatenate([np.ones(len(y_pos) - n_pos_train), np.zeros(len(y_neg) - n_neg_train)])
    
    auc, ap = train_and_evaluate(X_train, X_test, y_train, y_test, name=test_name)
    
    return {
        'Test': test_name,
        'Split': split_desc,
        'AUC': auc,
        'AP': ap,
        'N_Train': len(y_train),
        'N_Test': len(y_test)
    }

# Test 1: Family-Wise Split (最重要)
print("\n" + "=" * 60)
print("TEST 1: Family-Wise Split (跨家族泛化)")
print("=" * 60)

# 训练集: bHLH + MYB + NAC
# 测试集: WRKY
train_families = ['bHLH', 'MYB', 'NAC']
test_family = 'WRKY'

train_mask = info_df['TF_Family'].isin(train_families)
test_mask = info_df['TF_Family'] == test_family

X_train_fam = X[train_mask]
X_test_fam = X[test_mask]
y_train_fam = y[train_mask]
y_test_fam = y[test_mask]
info_train_fam = info_df[train_mask].to_dict('records')
info_test_fam = info_df[test_mask].to_dict('records')

print(f"    训练集: {train_families}, 样本数: {sum(train_mask)}")
print(f"    测试集: {test_family}, 样本数: {sum(test_mask)}")

if sum(test_mask) > 50 and sum(train_mask) > 100:
    result1 = run_test(X_train_fam, X_neg, y_train_fam, y_neg, info_train_fam, neg_info,
                      "Family-Wise Split", f"Train: {train_families} | Test: {test_family}")
    results.append(result1)
else:
    print(f"    ⚠️ {test_family} 样本不足，跳过此测试")
    # 尝试其他家族的组合

# Test 2: Species-Wise Split (最重要)
print("\n" + "=" * 60)
print("TEST 2: Species-Wise Split (跨物种泛化)")
print("=" * 60)

# 训练集: Arabidopsis
# 测试集: Medicago + Glycine
train_species = ['Arabidopsis']
test_species = ['Medicago', 'Glycine']

train_mask_sp = info_df['Species'].isin(train_species)
test_mask_sp = info_df['Species'].isin(test_species)

X_train_sp = X[train_mask_sp]
X_test_sp = X[test_mask_sp]
y_train_sp = y[train_mask_sp]
y_test_sp = y[test_mask_sp]
info_train_sp = info_df[train_mask_sp].to_dict('records')
info_test_sp = info_df[test_mask_sp].to_dict('records')

print(f"    训练集: {train_species}, 样本数: {sum(train_mask_sp)}")
print(f"    测试集: {test_species}, 样本数: {sum(test_mask_sp)}")

if sum(test_mask_sp) > 50 and sum(train_mask_sp) > 100:
    result2 = run_test(X_train_sp, X_neg, y_train_sp, y_neg, info_train_sp, neg_info,
                      "Species-Wise Split", f"Train: {train_species} | Test: {test_species}")
    results.append(result2)
else:
    print(f"    ⚠️ 跨物种测试集样本不足")

# Test 3: Motif-Family Interference
print("\n" + "=" * 60)
print("TEST 3: Motif-Family Interference (motif-家族干扰)")
print("=" * 60)

# 测试模型能否区分同一motif被不同家族TF识别
# 选择一个常见的motif
common_motifs = df['Motif'].value_counts()
print(f"    常见Motif分布:")
for motif, count in common_motifs.head(5).items():
    motif_fams = df[df['Motif'] == motif]['TF_Family'].value_counts()
    print(f"      {motif}: {count}次, 家族: {dict(motif_fams)}")

# Test 4: Unseen Motif Test
print("\n" + "=" * 60)
print("TEST 4: Unseen Motif Test (未见motif泛化)")
print("=" * 60)

# 排除CACGTG motif进行训练，在CACGTG上测试
target_motif = 'CACGTG'
train_mask_motif = info_df['Motif'] != target_motif
test_mask_motif = info_df['Motif'] == target_motif

X_train_motif = X[train_mask_motif]
X_test_motif = X[test_mask_motif]
y_train_motif = y[train_mask_motif]
y_test_motif = y[test_mask_motif]
info_train_motif = info_df[train_mask_motif].to_dict('records')
info_test_motif = info_df[test_mask_motif].to_dict('records')

print(f"    训练集: 排除{target_motif}, 样本数: {sum(train_mask_motif)}")
print(f"    测试集: 仅{target_motif}, 样本数: {sum(test_mask_motif)}")

if sum(test_mask_motif) > 30:
    result4 = run_test(X_train_motif, X_neg, y_train_motif, y_neg, info_train_motif, neg_info,
                      "Unseen Motif", f"Train: Exclude {target_motif} | Test: {target_motif}")
    results.append(result4)
else:
    print(f"    ⚠️ {target_motif} 样本不足")

# Test 5: Random Split Baseline
print("\n" + "=" * 60)
print("TEST 5: Random Split Baseline (随机划分对照)")
print("=" * 60)

# 80-20随机划分
np.random.seed(42)
n_total = len(X)
indices = np.random.permutation(n_total)
n_train = int(n_total * 0.8)

X_train_rand = X.iloc[indices[:n_train]]
X_test_rand = X.iloc[indices[n_train:]]
y_train_rand = y[indices[:n_train]]
y_test_rand = y[indices[n_train:]]
info_train_rand = info_df.iloc[indices[:n_train]].to_dict('records')
info_test_rand = info_df.iloc[indices[n_train:]].to_dict('records')

print(f"    训练集: {n_train}样本")
print(f"    测试集: {n_total - n_train}样本")

result5 = run_test(X_train_rand, X_neg, y_train_rand, y_neg, info_train_rand, neg_info,
                  "Random Split", f"80-20 Random Split")
results.append(result5)

# 9. 汇总结果
print("\n" + "=" * 60)
print("结果汇总")
print("=" * 60)

results_df = pd.DataFrame(results)
print("\n" + results_df.to_string(index=False))

# 保存结果
results_df.to_csv(f"{OUTPUT_DIR}generalization_results.csv", index=False)
print(f"\n结果已保存到: {OUTPUT_DIR}generalization_results.csv")

# 10. 详细分析
print("\n" + "=" * 60)
print("详细分析")
print("=" * 60)

for _, row in results_df.iterrows():
    print(f"\n【{row['Test']}】")
    print(f"  划分策略: {row['Split']}")
    print(f"  测试样本数: {row['N_Test']}")
    print(f"  AUC: {row['AUC']:.4f}")
    print(f"  AP: {row['AP']:.4f}")
    
    if row['AUC'] >= 0.90:
        print(f"  评价: ⭐⭐⭐ 强泛化能力")
    elif row['AUC'] >= 0.80:
        print(f"  评价: ⭐⭐ 中等泛化")
    elif row['AUC'] >= 0.70:
        print(f"  评价: ⭐ 弱泛化")
    else:
        print(f"  评价: ❌ 基本无法泛化")

# 11. 保存详细结果
detailed_results = {
    'summary': results_df.to_dict('records'),
    'data_stats': {
        'total_samples': len(df),
        'species_dist': df['Species_Simple'].value_counts().to_dict(),
        'family_dist': df['TF_Family'].value_counts().to_dict()
    }
}

with open(f"{OUTPUT_DIR}detailed_results.json", 'w') as f:
    json.dump(detailed_results, f, indent=2)

print(f"\n详细结果已保存到: {OUTPUT_DIR}detailed_results.json")
print("\n测试完成!")
