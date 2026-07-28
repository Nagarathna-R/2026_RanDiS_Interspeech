# train_offline.py
import torch
from torch.utils.data import Dataset, DataLoader
import yaml
import numpy as np
from tqdm.auto import tqdm
import os
import glob

from loss import create_loss_function
from logger import setup_logger
from confidence_model import create_confidence_model


class CEMFeatureDataset(Dataset):
    def __init__(self, sample_dir):
        self.sample_files = sorted(glob.glob(os.path.join(sample_dir, 'sample_*.pt')))
        print(f"Loaded {len(self.sample_files)} samples from {sample_dir}")
    def __len__(self): return len(self.sample_files)
    def __getitem__(self, idx): return torch.load(self.sample_files[idx], map_location='cpu')


def collate_fn(batch):
    all_f, all_t, info = [], [], []
    for s in batch:
        all_f.append(s['word_features']); all_t.append(s['word_gt_scores'])
        info.append({'n': len(s['word_gt_scores']), 'word_ops': s['word_ops'],
                     'hyp_text': s['hyp_text'], 'ref_text': s['ref_text']})
    return torch.cat(all_f, 0), torch.cat(all_t, 0), info


def apply_label_smoothing(targets, smoothing=0.05):
    if smoothing <= 0:
        return targets
    return targets * (1.0 - smoothing) + 0.5 * smoothing


def apply_mixup(features, targets, alpha=0.2):
    if alpha <= 0:
        return features, targets
    lam = np.random.beta(alpha, alpha)
    batch_size = features.size(0)
    index = torch.randperm(batch_size, device=features.device)
    mixed_features = lam * features + (1 - lam) * features[index]
    mixed_targets = lam * targets + (1 - lam) * targets[index]
    return mixed_features, mixed_targets


def train():
    config_file = "config.yaml"
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    suffix = "_continuous"
    log_file = config.get(f'log_file{suffix}', f'training_log{suffix}.txt')
    logger = setup_logger(log_file)
    logger.info("Training CEM (CONTINUOUS)")

    DEVICE = config['DEVICE']
    EPOCHS = config['EPOCHS']
    best_ckpt = config.get(f'best_loss_checkpoint{suffix}', config['best_loss_checkpoint'])
    ckpt_path = config.get(f'checkpoint{suffix}', config['checkpoint'])
    feature_dir = config.get('feature_output_dir_continuous', 'extracted_features_continuous')
    TRAIN_BS = config.get('OFFLINE_TRAIN_BS', 32)

    weight_decay = config.get('weight_decay', 1e-4)
    dropout = config.get('dropout', 0.3)
    noise_std = config.get('feature_noise_std', 0.05)
    label_smoothing = config.get('label_smoothing', 0.05)
    mixup_alpha = config.get('mixup_alpha', 0.2)
    grad_clip = config.get('gradient_clip_max_norm', 0.5)

    logger.info("--- Regularization Config ---")
    logger.info(f"  Dropout: {dropout}, BatchNorm: ON, Weight decay: {weight_decay}")
    logger.info(f"  Feature noise: {noise_std}, Label smoothing: {label_smoothing}")
    logger.info(f"  Mixup alpha: {mixup_alpha}, Gradient clip: {grad_clip}")

    trainloader = DataLoader(CEMFeatureDataset(os.path.join(feature_dir, "train")),
                             batch_size=TRAIN_BS, shuffle=True,
                             collate_fn=collate_fn, num_workers=2, pin_memory=True)
   
    confid_model = create_confidence_model(None, config['input_dim'], config['hidden_dim'],
                                           DEVICE, dropout=dropout)
    criterion = create_loss_function(config['loss'],
                                     a=config.get('shrinkage_loss_a', 2.0),
                                     c=config.get('shrinkage_loss_c', 0.5))

    optimizer = torch.optim.AdamW(confid_model.parameters(),
                                  lr=config['learning_rate'], weight_decay=weight_decay)

    for epoch in range(EPOCHS):
        logger.info(f"\n{'='*60}\nEpoch {epoch+1}/{EPOCHS}\n{'='*60}")

        confid_model.train()
        train_loss, n_train = 0, 0
        for features, targets, _ in tqdm(trainloader, desc=f"Train {epoch+1}", leave=False):
            optimizer.zero_grad()
            features = features.to(DEVICE)
            targets = targets.to(DEVICE)
            if noise_std > 0:
                features = features + noise_std * torch.randn_like(features)
            smoothed_targets = apply_label_smoothing(targets, label_smoothing)
            if mixup_alpha > 0 and features.size(0) > 1:
                features, smoothed_targets = apply_mixup(features, smoothed_targets, mixup_alpha)
            predicted = confid_model(features)
            loss = criterion(predicted, smoothed_targets)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(confid_model.parameters(), max_norm=grad_clip)
            optimizer.step()
            train_loss += loss.item(); n_train += 1

        avg_train = train_loss / n_train if n_train > 0 else 0
        logger.info(f"Train Loss: {avg_train:.6f}")

        torch.save({'epoch': epoch+1, 'train_loss': avg_train,
                    'model_state_dict': confid_model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()}, ckpt_path)

    logger.info("Training completed!")


if __name__ == "__main__":
    train()
