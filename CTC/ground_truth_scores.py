import torch
import numpy as np
import math


def compute_rank_score(posterior, ground_truth_idx, vocab_size):
    p_y = posterior[ground_truth_idx].item()
    rank = 1 + torch.sum(posterior > p_y).item()
    s_rank = 1.0 - (rank - 1) / (vocab_size - 1) 
    return s_rank


def compute_rao_score(posterior, ground_truth_idx):
    q = torch.zeros_like(posterior)
    q[ground_truth_idx] = 1.0
    diff = posterior - q
    D_rao = torch.sqrt(torch.sum(diff ** 2)).item()
    s_rao = 1.0 - (D_rao / math.sqrt(2))    
    return s_rao


def compute_combined_score(s_rank, s_rao, alpha=0.5):
    S = alpha * s_rank + (1 - alpha) * s_rao
    return S


def compute_token_level_score(soft_frame, ref_token_idx, vocab_size, alpha=0.5):
    s_rank = compute_rank_score(soft_frame, ref_token_idx, vocab_size)
    s_rao = compute_rao_score(soft_frame, ref_token_idx)
    score = compute_combined_score(s_rank, s_rao, alpha)   
    return score


def compute_word_score_correct(soft, word_offset, ref_word, tokenizer, vocab_size, alpha=0.5):
    pipe_word, start_frame, end_frame = word_offset
    tokens = pipe_word.split('|')
    word_token_ids = []
    for token in tokens:
        if token != '@': 
            try:
                token_id = tokenizer.encode_as_ids(token)[0] if tokenizer.encode_as_ids(token) else 0
                word_token_ids.append(token_id)
            except:
                pass
    
    if not word_token_ids:
        return 0.0

    token_scores = []
    frame_idx = start_frame
    for token_id in word_token_ids:
        while frame_idx <= end_frame and frame_idx < len(soft):
            if frame_idx < len(soft):
                soft_frame = soft[frame_idx]
                score = compute_token_level_score(soft_frame, token_id, vocab_size, alpha)
                token_scores.append(score)
                break
            frame_idx += 1
        frame_idx += 1

    if len(token_scores) > 0:
        word_score = sum(token_scores) / len(token_scores)
    else:
        word_score = 0.0
    
    return word_score


def compute_word_score_substitution(soft, word_offset, ref_word, tokenizer, vocab_size, alpha=0.5):
    pipe_word, start_frame, end_frame = word_offset
    tokens = pipe_word.split('|')
    hyp_token_ids = []
    for token in tokens:
        if token != '@': 
            try:
                token_id = tokenizer.encode_as_ids(token)[0] if tokenizer.encode_as_ids(token) else 0
                hyp_token_ids.append(token_id)
            except:
                pass
    
    ref_token_ids = tokenizer.encode_as_ids(ref_word)
    num_tokens = min(len(ref_token_ids), len(hyp_token_ids))
    
    if num_tokens == 0:
        return 0.0
    token_scores = []
    frame_idx = start_frame
    for i in range(num_tokens):
        ref_token_id = ref_token_ids[i]
        while frame_idx <= end_frame and frame_idx < len(soft):
            if frame_idx < len(soft):
                soft_frame = soft[frame_idx]
                score = compute_token_level_score(soft_frame, ref_token_id, vocab_size, alpha)
                token_scores.append(score)
                break
            frame_idx += 1
        frame_idx += 1
    
    if len(token_scores) > 0:
        word_score = sum(token_scores) / len(token_scores)
    else:
        word_score = 0.0
    
    return word_score


def compute_ground_truth_scores(references, HYP, uncollapsed_HYP, word_ops_list,  ref_j_list, hyp_j_list, word_offset_list, soft, tokenizer, vocab_size, alpha=0.5):
    batch_size = len(word_ops_list)
    word_score_list = []
    for m in range(batch_size):
        soft_sample = soft[m]  
        word_scores = []
        offset_idx = 0  
        for i in range(len(word_ops_list[m])):
            op = word_ops_list[m][i]
            
            if op == 'D': 
                continue
            
            if offset_idx >= len(word_offset_list[m]):
                word_scores.append(0.0)
                continue
            
            elif op == 'I':
                score = 0.0
                word_scores.append(score)
                offset_idx += 1 
            
            elif op == 'S': 
                score = compute_word_score_substitution(
                    soft_sample,
                    word_offset_list[m][offset_idx], 
                    ref_j_list[m][i],  
                    tokenizer,
                    vocab_size,
                    alpha
                )
                word_scores.append(score)
                offset_idx += 1 
            
            elif op == 'C':  
                score = compute_word_score_correct(
                    soft_sample,
                    word_offset_list[m][offset_idx], 
                    ref_j_list[m][i],
                    tokenizer,
                    vocab_size,
                    alpha
                )
                word_scores.append(score)
                offset_idx += 1 
        
        word_score_list.append(word_scores)
    
    return word_score_list
