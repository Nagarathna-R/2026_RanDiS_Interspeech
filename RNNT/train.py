# train.py
import torch
import torch.nn as nn
import pandas as pd
from tqdm.auto import tqdm
import yaml
import numpy as np

from datasetload import Dataset_loader, collate_batch
from asr_model import load_asr_model
from confidence_model import create_confidence_model 
from loss import create_loss_function
from ground_truth_scores import compute_ground_truth_scores
from logger import setup_logger
from utils import (
    fetch_word_ops,
    rnnt_forward_with_emissions,
    map_tokens_to_words_from_timestamps,
    extract_features_for_words,
    save_checkpoint_confid,
    apply_specaugment_if_training,
    get_embeddings,
    extract_acoustic_features,
    setup_decoding, 
)

def train_one_batch(confid_model, optimizer, criterion, batch, asr_model,
                    device, tokenizer, vocab_size, alpha):

    confid_model.train()
    optimizer.zero_grad()

    input_signal_list, input_signal_length_list, references = batch
    input_signal = input_signal_list.to(device)
    input_signal_length = input_signal_length_list.to(device)

    preprocessed_signal, preprocessed_length = asr_model.preprocessor(
        input_signal=input_signal,
        length=input_signal_length.float()
    )

    preprocessed_signal = apply_specaugment_if_training(
        preprocessed_signal, training=True, freq_masks=2, time_masks=10,
        freq_width=27, time_width=100
    )

    enc_outs_proj, enc_lengths, decoded_texts, timesteps_lists, Du_lists, softmax_lists, token_ids_lists, hypotheses = \
        rnnt_forward_with_emissions(asr_model, preprocessed_signal, preprocessed_length)

    HYP = decoded_texts

    if all(h == '' or h is None for h in HYP):
        return 0

    valid_indices = [i for i, h in enumerate(HYP) if h != '' and h is not None and isinstance(h, str)]
    if len(valid_indices) == 0:
        return 0

    valid_HYP = [HYP[i] for i in valid_indices]
    valid_refs = [references[i] for i in valid_indices]
    valid_hypotheses = [hypotheses[i] for i in valid_indices]
    valid_Du_lists = [Du_lists[i] for i in valid_indices]
    valid_timesteps_lists = [timesteps_lists[i] for i in valid_indices]
    valid_softmax_lists = [softmax_lists[i] for i in valid_indices]

    word_ops_list, ref_j_list, hyp_j_list = fetch_word_ops(valid_refs, valid_HYP)

    word_offset_lists = []
    batch_acoustic_features = []
    valid_sample_mask = []  
    for i in range(len(valid_HYP)):
        if valid_HYP[i] == '' or len(valid_timesteps_lists[i]) == 0 or len(valid_Du_lists[i]) == 0:
            valid_sample_mask.append(False)
            continue

        valid_sample_mask.append(True)

        word_offsets = map_tokens_to_words_from_timestamps(valid_hypotheses[i])
        word_offset_lists.append(word_offsets)

        enc_windows = get_embeddings(
            k=1,
            timesteps_list=valid_timesteps_lists[i],
            enc_outs_proj=enc_outs_proj[valid_indices[i]]
        )
        acoustic_feats = extract_acoustic_features(enc_windows, valid_Du_lists[i])
        batch_acoustic_features.append(torch.stack(acoustic_feats))

    final_word_ops_list = [word_ops_list[i] for i, mask in enumerate(valid_sample_mask) if mask]
    final_refs = [valid_refs[i] for i, mask in enumerate(valid_sample_mask) if mask]
    final_HYP = [valid_HYP[i] for i, mask in enumerate(valid_sample_mask) if mask]
    final_ref_j_list = [ref_j_list[i] for i, mask in enumerate(valid_sample_mask) if mask]
    final_hyp_j_list = [hyp_j_list[i] for i, mask in enumerate(valid_sample_mask) if mask]
    final_softmax_lists = [valid_softmax_lists[i] for i, mask in enumerate(valid_sample_mask) if mask]

    if len(final_HYP) == 0:
        return 0

    try:
        actual_score_list = compute_ground_truth_scores(
            final_refs, final_HYP, None,
            final_word_ops_list, final_ref_j_list, final_hyp_j_list,
            word_offset_lists, final_softmax_lists, tokenizer, vocab_size, alpha
        )
    except Exception as e:
        print(f"Error in compute_ground_truth_scores: {e}")
        return 0

    input_stack = extract_features_for_words(batch_acoustic_features, word_offset_lists)

    if input_stack.shape[0] == 0:
        return 0

    predicted_scores = confid_model(input_stack).reshape(-1)
    actual_score_flat = [item for sublist in actual_score_list for item in sublist]

    if len(actual_score_flat) == 0:
        return 0

    target_score = torch.FloatTensor(actual_score_flat).to(device)
    loss = criterion(predicted_scores, target_score)

    assert loss.grad_fn is not None, "Loss has no computation graph!"

    loss.backward()
    loss.requires_grad_(True)

    torch.nn.utils.clip_grad_norm_(confid_model.parameters(), max_norm=0.5)
    optimizer.step()

    return loss.item()


_SKIP_RESULT = (0, {})

def train():
    config_file = "config.yaml"

    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    log_file = config.get('log_file', 'training_log.txt')
    logger = setup_logger(log_file)
    logger.info(f" Starting Confidence Model Training")
    logger.info(f"Config: {config_file}")

    DEVICE = config['DEVICE']
    asr_checkpoint_path = config['asr_model_path']
    TRAIN_BS = config['TRAIN_BS']
    DEV_BS = config['DEV_BS']
    EPOCHS = config['EPOCHS']
    input_dim = config['input_dim']
    hidden_dim = config['hidden_dim']
    learning_rate = config['learning_rate']
    train_dataset = config['train_dataset']
    dev_dataset = config['dev_dataset']
    best_loss_checkpoint = config['best_loss_checkpoint']
    checkpoint = config['checkpoint']
    loss_type = config['loss']
    alpha = config['alpha']

    shrinkage_a = config.get('shrinkage_loss_a', 2.0)
    shrinkage_c = config.get('shrinkage_loss_c', 0.5)

    logger.info(f"Loading datasets: train={train_dataset}, dev={dev_dataset}")

    asr_model, vocab_size, vocab = load_asr_model(asr_checkpoint_path, device=DEVICE)
    tokenizer = asr_model.tokenizer
    setup_decoding(asr_model)

    logger.info(f" ASR loaded: vocab_size={vocab_size}")

    confid_model = create_confidence_model(None, input_dim, hidden_dim, DEVICE)
    criterion = create_loss_function(loss_type, a=shrinkage_a, c=shrinkage_c)
    optimizer = torch.optim.Adam(confid_model.parameters(), lr=learning_rate)

    df_train = pd.read_csv(train_dataset, sep='\t', header=None)

    logger.info(f"Dataset sizes: train={len(df_train)}")

    trainloader = torch.utils.data.DataLoader(
        Dataset_loader(df_train),
        batch_size=TRAIN_BS,
        shuffle=True,
        collate_fn=collate_batch,
        drop_last=True,
        num_workers=4,
        pin_memory=True
    )

    best_loss = float('inf')

    for epoch in range(EPOCHS):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Epoch {epoch + 1}/{EPOCHS}")
        logger.info(f"{'=' * 60}")

        confid_model.train()
        train_loss = 0
        n_train_batches = 0

        train_pbar = tqdm(trainloader, desc=f"Train Epoch {epoch + 1}", leave=False)
        for batch_idx, batch in enumerate(train_pbar):
            loss = train_one_batch(
                confid_model, optimizer, criterion,
                batch, asr_model, DEVICE,
                tokenizer, vocab_size, alpha
            )

            if loss != 0:
                train_loss += loss
                n_train_batches += 1

            train_pbar.set_postfix({'loss': f'{loss:.4f}' if loss != 0 else 'skip'})

        avg_train_loss = train_loss / n_train_batches if n_train_batches > 0 else 0
        logger.info(f"Train Loss: {avg_train_loss:.6f} (valid batches: {n_train_batches}/{len(trainloader)})")

        
        logger.info(f"\n{'=' * 60}")
        logger.info(f"EPOCH {epoch + 1} SUMMARY")
        logger.info(f"{'=' * 60}")
        logger.info(f"Train Loss: {avg_train_loss:.6f}")

        save_checkpoint_confid(confid_model, optimizer, avg_train_loss, epoch + 1, checkpoint)
        logger.info(f"Checkpoints saved\n")
        logger.info(f"Epoch {epoch + 1} Summary: Train={avg_train_loss:.6f}")

    logger.info(f"\nFINAL BEST Loss: {best_loss:.6f}")
    logger.info("Training completed!")


if __name__ == "__main__":
    train()
