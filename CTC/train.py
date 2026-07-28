import torch
import torch.nn as nn
from torch.autograd import Variable
import pandas as pd
from tqdm.auto import tqdm
import sentencepiece as spm
from traitlets import This
import yaml
import copy
import os
import torchaudio

from datasetload import Dataset_loader, collate_batch
from logger import setup_logger
from asr_model import load_asr_model
from confidence_model import create_confidence_model
from loss import create_loss_function
from ground_truth_scores import compute_ground_truth_scores
from utils import (
    fetch_word_ops,
    find_pred_ranges,
    conformer_forward,           
    extract_features_for_words,
    save_checkpoint_confid
)

import numpy as np


def train_one_batch(confid_model, optimizer, criterion, batch, asr_model, device, batch_size, vocab, sp, alpha, logger=None, batch_idx=0, epoch=0):
    
    confid_model.train()
    optimizer.zero_grad() 

    input_signal_list, input_signal_length_list, references = batch

    processed_signal, processed_signal_length = asr_model.preprocessor(
        input_signal=input_signal_list.to(device),
        length=torch.tensor(input_signal_length_list, dtype=torch.float32).to(device)
    )

    freq_masking = torchaudio.transforms.FrequencyMasking(freq_mask_param=27).to(device)
    time_masking = torchaudio.transforms.TimeMasking(time_mask_param=100).to(device)
    processed_signal = freq_masking(processed_signal)
    processed_signal = time_masking(processed_signal)

    encoded, decoder_out, soft, HYP, uncollapsed_HYP, with_blank_ids_list = conformer_forward(
        asr_model, processed_signal, processed_signal_length, vocab
    )

    word_ops_list, ref_j_list, hyp_j_list = fetch_word_ops(references, HYP, batch_size)

    word_offset_list = find_pred_ranges(asr_model, with_blank_ids_list, HYP, vocab, uncollapsed_HYP)

    skip_batch = False
    for m in range(batch_size):
        expected_words = sum(1 for op in word_ops_list[m] if op != 'D')
        actual_words = len(word_offset_list[m])
        
        if actual_words < expected_words:
            skip_batch = True
            if batch_size <= 4:  
                logger.debug(f"Skipping batch: Sample {m} has incomplete word mapping ({actual_words}/{expected_words})")
            break
    
    if skip_batch:
        return 0 

    actual_score_list = compute_ground_truth_scores(
        references, HYP, uncollapsed_HYP,
        word_ops_list, ref_j_list, hyp_j_list,
        word_offset_list, soft, vocab, sp, alpha
    )

    input_stack = extract_features_for_words(encoded, decoder_out, soft, word_offset_list)

    actual_score_flat = []
    for sublist in actual_score_list:
        for item in sublist:
            actual_score_flat.append(item)
    
    if input_stack.shape[0] != len(actual_score_flat):
        logger.debug(f"Skipping batch: Feature/score mismatch ({input_stack.shape[0]} vs {len(actual_score_flat)})")
        return 0

    predicted_scores = confid_model(input_stack)  

    predicted_scores = predicted_scores.squeeze(dim=-1)  

    target_score = torch.FloatTensor(actual_score_flat).to(device)

    target_score.requires_grad = False

    loss = criterion(predicted_scores, target_score)

    loss.backward()
    torch.nn.utils.clip_grad_norm_(confid_model.parameters(), max_norm=0.5)
    optimizer.step()
    
    return loss.item()


def train():

    config_file = "config.yaml"
    
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    DEVICE = config['DEVICE']
    asr_checkpoint_path = config['asr_model_path']
    spm_model_path = config['spm_model_path']
    TRAIN_BS = config['TRAIN_BS']
    EPOCHS = config['EPOCHS']
    confid_model_name = config['confid_model']
    input_dim = config['input_dim']
    hidden_dim = config['hidden_dim']
    learning_rate = config['learning_rate']
    train_dataset = config['train_dataset']
    checkpoint = config['checkpoint']
    loss_type = config['loss']
    audio_root = config['audio_root']
    alpha = config['alpha']

    shrinkage_a = config.get('shrinkage_loss_a', 2.0)
    shrinkage_c = config.get('shrinkage_loss_c', 0.5)

    log_file = config['log_file']
    logger = setup_logger(log_file)
    
    logger.info("TRAINING SESSION STARTED")

    logger.info(f"Configuration file: {config_file}")
    logger.info(f"Log file: {log_file}")

    asr_model, vocab = load_asr_model(asr_checkpoint_path, device=DEVICE)
    
    sp = spm.SentencePieceProcessor()
    sp.load(spm_model_path)
    logger.info(f"Loaded tokenizer from: {spm_model_path}")

    confid_model = create_confidence_model(
        model_type=confid_model_name,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        device=DEVICE
    )

    criterion = create_loss_function(
        loss_type=loss_type,
        a=shrinkage_a,
        c=shrinkage_c
    )

    optimizer = torch.optim.Adam(
        confid_model.parameters(),
        lr=learning_rate,
        weight_decay=1e-05,
        betas=(0.9, 0.98),
        eps=1e-9
    )

    df_train = pd.read_csv(train_dataset, sep='\t', header=None)

    logger.info(f"Training samples: {len(df_train)}")

    df_train = df_train.sample(frac=1).reset_index(drop=True)
    
    trainset = Dataset_loader(df_train)
    
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=TRAIN_BS,
        shuffle=True,
        collate_fn=collate_batch,
        drop_last=True,
        num_workers=0,
        pin_memory=True
    )
    
    logger.info(f"Training batches per epoch: {len(trainloader)}")

    best_loss = float('inf')
    
    for epoch in tqdm(range(EPOCHS), desc="Epochs"):

        confid_model.train()
        train_loss = 0
        num_train_batches = 0
        
        for batch_idx, batch in enumerate(tqdm(trainloader, desc="Training")):
            batch_loss = train_one_batch(
                confid_model, optimizer, criterion, batch,
                asr_model, DEVICE, TRAIN_BS, vocab, sp, alpha, logger
            )
            
            if batch_loss != 0:  
                train_loss += batch_loss
                num_train_batches += 1
        
        avg_train_loss = train_loss / num_train_batches if num_train_batches > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS} - Average Training Loss: {avg_train_loss:.6f}")

        logger.info(f"EPOCH {epoch+1} SUMMARY")
        logger.info(f"Train Loss: {avg_train_loss:.6f}")

        save_checkpoint_confid(
            confid_model, optimizer, avg_train_loss, epoch+1, checkpoint
        )
    
    logger.info("TRAINING COMPLETE!")

if __name__ == "__main__":
    train()
