"""
10b_gnn_5fold_scaffold_cv.py
Attention-based GNN trained under Murcko scaffold-grouped 5-fold CV.

Changes vs. 10_gnn_5fold.py:
  - StratifiedGroupKFold on Murcko scaffolds; no scaffold shared across folds.
  - StandardScaler for global descriptors is fitted on each training fold only.
  - Outputs use a `scaffold_cv` suffix.
  - Temperature scaling is fitted on the validation fold and reported as
    validation-fold calibration (not strictly out-of-fold).
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef,
)
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ==================== GNN configuration ====================
GNN_CONFIG = {
    'batch_size': 64,
    'hidden_dim': 128,
    'heads': 8,
    'dropout': 0.2,
    'lr': 5e-4,
    'weight_decay': 5e-4,
    'epochs': 300,
    'patience': 40,
    'device': 'cpu',
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,
    'drop_edge_prob': 0.1,
    'use_ema': True,
    'ema_decay': 0.999,
    'label_smoothing': 0.1,
}

torch.manual_seed(config.RANDOM_STATE)
np.random.seed(config.RANDOM_STATE)


# ==================== Feature engineering ====================
def get_atom_features(atom):
    hybrid = atom.GetHybridization()
    features = [
        atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
        atom.GetTotalNumHs(), int(atom.GetIsAromatic()), int(atom.IsInRing()),
        int(atom.IsInRingSize(5)), int(atom.IsInRingSize(6)),
        atom.GetExplicitValence(), atom.GetMass() / 100.0,
        int(atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED),
        int(atom.GetNumRadicalElectrons() > 0),
    ]
    features += [
        hybrid == Chem.rdchem.HybridizationType.SP,
        hybrid == Chem.rdchem.HybridizationType.SP2,
        hybrid == Chem.rdchem.HybridizationType.SP3,
        hybrid == Chem.rdchem.HybridizationType.SP3D,
        hybrid == Chem.rdchem.HybridizationType.SP3D2,
    ]
    return features


def get_bond_features(bond):
    bt = bond.GetBondType()
    return [
        bt == Chem.rdchem.BondType.SINGLE, bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE, bt == Chem.rdchem.BondType.AROMATIC,
        int(bond.GetIsConjugated()), int(bond.IsInRing()),
    ]


def get_global_features(mol):
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, config.MORGAN_RADIUS,
                                               nBits=config.MORGAN_NBITS)
    fp_arr = np.array(fp, dtype=np.float32)
    desc = np.array([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.HeavyAtomCount(mol), Descriptors.NumRotatableBonds(mol),
        Descriptors.NumAliphaticRings(mol), Descriptors.NumAromaticRings(mol),
        rdMolDescriptors.CalcNumHBA(mol), rdMolDescriptors.CalcNumHBD(mol),
        Descriptors.FractionCSP3(mol),
    ], dtype=np.float32)
    return np.concatenate([desc, fp_arr])


def mol_to_graph(smiles, label):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    x = torch.tensor([get_atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index += [[i, j], [j, i]]
        feat = get_bond_features(bond)
        edge_attr += [feat, feat]
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)
    global_feat = get_global_features(mol)
    y = torch.tensor([label], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                global_feat=global_feat, y=y, smiles=smiles), global_feat


# ==================== Augmentation / Model / Loss / EMA / Calibration ====================
def augment_graph(data, drop_edge_prob=0.1):
    if drop_edge_prob > 0 and data.edge_index.size(1) > 0:
        mask = torch.rand(data.edge_index.size(1)) > drop_edge_prob
        data.edge_index = data.edge_index[:, mask]
        if data.edge_attr is not None:
            data.edge_attr = data.edge_attr[mask]
    return data


class ToxicityGNN(nn.Module):
    def __init__(self, node_dim, edge_dim, global_dim, hidden_dim=128, heads=8, dropout=0.2):
        super().__init__()
        self.conv1 = GATConv(node_dim, hidden_dim, heads=heads, concat=False,
                             edge_dim=edge_dim, dropout=dropout)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=heads, concat=False,
                             edge_dim=edge_dim, dropout=dropout)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=heads, concat=False,
                             edge_dim=edge_dim, dropout=dropout)
        self.bn3 = nn.BatchNorm1d(hidden_dim)
        self.conv4 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False,
                             edge_dim=edge_dim, dropout=dropout)
        self.bn4 = nn.BatchNorm1d(hidden_dim)

        self.res_proj = nn.Linear(node_dim, hidden_dim) if node_dim != hidden_dim else None
        self.jk_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128)
        )
        graph_dim = hidden_dim * 4
        self.classifier = nn.Sequential(
            nn.Linear(graph_dim + 128, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, edge_index, edge_attr, batch, global_feat):
        batch_size = batch.max().item() + 1
        global_feat = global_feat.view(batch_size, -1)

        x0 = self.res_proj(x) if self.res_proj is not None else x
        x1 = F.relu(self.bn1(self.conv1(x, edge_index, edge_attr)))
        x1 = x1 + x0 if x1.shape == x0.shape else x1
        x2 = F.relu(self.bn2(self.conv2(x1, edge_index, edge_attr)))
        x2 = x2 + x1
        x3 = F.relu(self.bn3(self.conv3(x2, edge_index, edge_attr)))
        x3 = x3 + x2
        x4 = F.relu(self.bn4(self.conv4(x3, edge_index, edge_attr)))

        x_jk = self.jk_proj(torch.cat([x1, x2, x3, x4], dim=-1))
        x_mean = global_mean_pool(x_jk, batch)
        x_max = global_max_pool(x_jk, batch)
        graph_feat = torch.cat([x_mean, x_max], dim=-1)

        global_feat = self.global_proj(global_feat)
        combined = torch.cat([graph_feat, global_feat], dim=-1)
        return self.classifier(combined)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        if self.label_smoothing > 0:
            targets = targets * (1 - 2 * self.label_smoothing) + self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(
            inputs, targets, pos_weight=self.pos_weight, reduction='none'
        )
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.shadow[name]

    def get_shadow_state(self):
        return {k: v.clone() for k, v in self.shadow.items()}


class TemperatureScaler:
    def __init__(self):
        self.temperature = None

    def fit(self, logits, labels):
        self.temperature = nn.Parameter(torch.ones(1).to(logits.device))
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=50)

        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = logits / self.temperature.abs()
            loss = F.binary_cross_entropy_with_logits(scaled_logits, labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        self.temperature.data = self.temperature.data.abs()
        return self

    def scale(self, logits):
        return logits / self.temperature.abs()

    def predict_proba(self, logits):
        return torch.sigmoid(self.scale(logits))


class EarlyStopping:
    def __init__(self, patience=40, delta=0.0005):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_auc, model):
        if self.best_score is None or val_auc > self.best_score + self.delta:
            self.best_score = val_auc
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ==================== Train/eval ====================
def train_epoch(model, loader, optimizer, criterion, device, ema=None, drop_edge_prob=0.1):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        data = augment_graph(data, drop_edge_prob=drop_edge_prob)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat)
        loss = criterion(out.view(-1), data.y.view(-1))
        loss.backward()
        optimizer.step()
        if ema is not None:
            ema.update()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat)
        probs = torch.sigmoid(out).view(-1).cpu().numpy()
        all_preds.extend(np.atleast_1d(probs))
        all_labels.extend(data.y.cpu().numpy())
    y_true = np.array(all_labels)
    y_prob = np.array(all_preds)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        'AUC': roc_auc_score(y_true, y_prob),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'ACC': accuracy_score(y_true, y_pred),
        'BA': balanced_accuracy_score(y_true, y_pred),
        'MCC': matthews_corrcoef(y_true, y_pred),
    }


# ==================== Dataset construction ====================
def build_dataset(df):
    graphs, global_feats, keep_idx = [], [], []
    for idx, row in df.iterrows():
        g, gf = mol_to_graph(row['smiles'], row['label'])
        if g is not None:
            graphs.append(g)
            global_feats.append(gf)
            keep_idx.append(idx)
    return graphs, np.stack(global_feats), keep_idx


def scale_global_feats(graphs, train_idx, val_idx):
    """Fit StandardScaler on the training fold only and transform both folds."""
    def _to_np(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    train_feats = np.stack([_to_np(graphs[i].global_feat) for i in train_idx]).astype(np.float32)
    val_feats = np.stack([_to_np(graphs[i].global_feat) for i in val_idx]).astype(np.float32)

    scaler = StandardScaler()
    train_feats[:, :10] = scaler.fit_transform(train_feats[:, :10])
    val_feats[:, :10] = scaler.transform(val_feats[:, :10])

    for j, i in enumerate(train_idx):
        graphs[i].global_feat = torch.tensor(train_feats[j], dtype=torch.float)
    for j, i in enumerate(val_idx):
        graphs[i].global_feat = torch.tensor(val_feats[j], dtype=torch.float)
    return scaler


def train_fold(train_g, val_g, fold_idx, dims):
    device = torch.device(GNN_CONFIG['device'])
    train_loader = DataLoader(train_g, batch_size=GNN_CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_g, batch_size=GNN_CONFIG['batch_size'])

    model = ToxicityGNN(dims['node'], dims['edge'], dims['global'],
                        hidden_dim=GNN_CONFIG['hidden_dim'],
                        heads=GNN_CONFIG['heads'],
                        dropout=GNN_CONFIG['dropout']).to(device)

    train_labels = [g.y.item() for g in train_g]
    pos_weight = (len(train_labels) - sum(train_labels)) / sum(train_labels) if sum(train_labels) > 0 else 1.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=GNN_CONFIG['lr'],
                                  weight_decay=GNN_CONFIG['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=1e-6
    )
    criterion = FocalLoss(
        alpha=GNN_CONFIG['focal_alpha'],
        gamma=GNN_CONFIG['focal_gamma'],
        pos_weight=torch.tensor([pos_weight], device=device),
        label_smoothing=GNN_CONFIG['label_smoothing']
    )
    ema = EMA(model, decay=GNN_CONFIG['ema_decay']) if GNN_CONFIG['use_ema'] else None
    early_stopper = EarlyStopping(patience=GNN_CONFIG['patience'])

    print(f"\n{'=' * 55}")
    print(f"Fold {fold_idx + 1}/{config.N_FOLDS}")
    print(f"{'=' * 55}")

    for epoch in range(1, GNN_CONFIG['epochs'] + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device,
                           ema=ema, drop_edge_prob=GNN_CONFIG['drop_edge_prob'])
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(epoch + val_metrics['AUC'])

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Val AUC: {val_metrics['AUC']:.4f} | F1: {val_metrics['F1']:.3f}")

        early_stopper(val_metrics['AUC'], model)
        if early_stopper.early_stop:
            print(f">>> Early stopping at epoch {epoch} (best Val AUC: {early_stopper.best_score:.4f})")
            break

    model.load_state_dict(early_stopper.best_state)
    best_auc = early_stopper.best_score
    best_state = early_stopper.best_state

    if ema is not None:
        ema.apply_shadow()
        ema_metrics = evaluate(model, val_loader, device)
        if ema_metrics['AUC'] > best_auc:
            best_auc = ema_metrics['AUC']
            best_state = ema.get_shadow_state()
            print(f">>> Using EMA weights (Val AUC: {ema_metrics['AUC']:.4f})")
        else:
            model.load_state_dict(early_stopper.best_state)

    return best_state, best_auc


# ==================== Scaffold-grouped 5-fold CV ====================
def cross_validate(df):
    device = torch.device(GNN_CONFIG['device'])

    df = df.copy()
    df["scaffold"] = df["smiles"].apply(
        lambda s: MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(str(s).strip()), includeChirality=False
        ) if Chem.MolFromSmiles(str(s).strip()) is not None else None
    )
    df = df.dropna(subset=["scaffold"]).reset_index(drop=True)

    graphs, global_arr, keep_idx = build_dataset(df)
    df_valid = df.loc[keep_idx].reset_index(drop=True)
    labels = np.array([int(g.y.item()) for g in graphs])
    scaffolds = df_valid["scaffold"].values

    assert len(graphs) == len(df_valid) == len(labels) == len(scaffolds)

    node_dim = graphs[0].x.shape[1]
    edge_dim = graphs[0].edge_attr.shape[1]
    global_dim = graphs[0].global_feat.shape[0]
    dims = {'node': node_dim, 'edge': edge_dim, 'global': global_dim}

    sgkf = StratifiedGroupKFold(
        n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )

    fold_states, fold_temps, fold_metrics = [], [], []
    oof_preds = np.zeros(len(graphs))
    oof_labels = np.zeros(len(graphs))

    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(np.zeros(len(labels)), labels, groups=scaffolds)
    ):
        assert set(scaffolds[train_idx]).isdisjoint(set(scaffolds[val_idx])), \
            f"Scaffold leakage in fold {fold}"

        print(f"\nFold {fold + 1}: train {len(train_idx)}, val {len(val_idx)}, "
              f"scaffolds {len(set(scaffolds[train_idx]))}/{len(set(scaffolds[val_idx]))}")

        # Fit scaler on training fold only
        scale_global_feats(graphs, train_idx, val_idx)

        train_g = [graphs[i] for i in train_idx]
        val_g = [graphs[i] for i in val_idx]

        state, best_auc = train_fold(train_g, val_g, fold, dims)
        fold_states.append(state)

        model = ToxicityGNN(dims['node'], dims['edge'], dims['global'],
                            hidden_dim=GNN_CONFIG['hidden_dim'],
                            heads=GNN_CONFIG['heads'],
                            dropout=0).to(device)
        model.load_state_dict(state)
        model.eval()

        val_loader = DataLoader(val_g, batch_size=GNN_CONFIG['batch_size'])
        fold_logits, fold_labs = [], []
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                out = model(data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat)
                fold_logits.extend(out.view(-1).cpu().numpy())
                fold_labs.extend(data.y.cpu().numpy())

        logits_tensor = torch.tensor(fold_logits, dtype=torch.float, device=device)
        labels_tensor = torch.tensor(fold_labs, dtype=torch.float, device=device)
        temp_scaler = TemperatureScaler()
        temp_scaler.fit(logits_tensor, labels_tensor)
        fold_temps.append(temp_scaler.temperature.item())

        calibrated_probs = temp_scaler.predict_proba(logits_tensor).detach().cpu().numpy()
        for i, idx in enumerate(val_idx):
            oof_preds[idx] = calibrated_probs[i]
            oof_labels[idx] = fold_labs[i]

        m = {
            'AUC': roc_auc_score(fold_labs, calibrated_probs),
            'F1': f1_score(fold_labs, (calibrated_probs >= 0.5).astype(int), zero_division=0),
            'ACC': accuracy_score(fold_labs, (calibrated_probs >= 0.5).astype(int)),
            'BA': balanced_accuracy_score(fold_labs, (calibrated_probs >= 0.5).astype(int)),
            'MCC': matthews_corrcoef(fold_labs, (calibrated_probs >= 0.5).astype(int)),
        }
        fold_metrics.append(m)
        print(f"Fold {fold + 1} done | AUC {m['AUC']:.4f} | F1 {m['F1']:.3f} | T = {temp_scaler.temperature.item():.4f}")

    oof_auc = roc_auc_score(oof_labels, oof_preds)

    print(f"\n{'=' * 55}")
    print("Scaffold-grouped 5-fold summary")
    print(f"Fold AUCs    : {[f'{m['AUC']:.4f}' for m in fold_metrics]}")
    print(f"Mean AUC     : {np.mean([m['AUC'] for m in fold_metrics]):.4f} +/- {np.std([m['AUC'] for m in fold_metrics]):.4f}")
    print(f"OOF AUC      : {oof_auc:.4f}")
    print(f"Temperatures : {[f'{t:.4f}' for t in fold_temps]}")
    print(f"{'=' * 55}")

    summary_rows = []
    for metric in ['AUC', 'F1', 'ACC', 'BA', 'MCC']:
        vals = [m[metric] for m in fold_metrics]
        summary_rows.append({
            'Model': 'GNN',
            'Metric': metric,
            'Mean': np.mean(vals),
            'SD': np.std(vals),
        })
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(config.RESULTS_DIR, 'scaffold_cv_gnn_summary.csv'), index=False
    )

    torch.save({
        'fold_models': fold_states,
        'fold_temps': fold_temps,
        'fold_metrics': fold_metrics,
        'oof_auc': oof_auc,
        'config': GNN_CONFIG,
        'dims': dims,
    }, os.path.join(config.MODEL_DIR, 'gnn_5fold_scaffold_cv.pt'))

    np.save(os.path.join(config.RESULTS_DIR, 'scaffold_cv_gnn_prob_calibrated.npy'), oof_preds)
    np.save(os.path.join(config.RESULTS_DIR, 'scaffold_cv_gnn_label_calibrated.npy'), oof_labels)
    print("Scaffold-CV GNN outputs saved.")

    return fold_states, fold_temps, oof_preds, oof_labels


if __name__ == "__main__":
    df = pd.read_csv(config.CSV_PATH)
    cross_validate(df)