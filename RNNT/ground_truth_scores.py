

import torch
import jiwer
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

def compute_token_level_score(posterior, ground_truth_idx, vocab_size, alpha=0.5):

    s_rank = compute_rank_score(posterior, ground_truth_idx, vocab_size)
    
    s_rao = compute_rao_score(posterior, ground_truth_idx)
    
    score = compute_combined_score(s_rank, s_rao, alpha)

    
    return score

def compute_word_score_correct(soft_list, word_offset, vocab_size, tokenizer, alpha=0.5):

    word, start_idx, end_idx, token_ids = word_offset  
    
    token_scores = []
    for tok_idx in range(start_idx, end_idx + 1):
        if tok_idx >= len(soft_list):
            continue
        
        posterior = soft_list[tok_idx]  # Tensor[V+1]
        ground_truth_idx = token_ids[tok_idx - start_idx]  # Token ID
        
        score = compute_token_level_score(posterior, ground_truth_idx, vocab_size, alpha)
        token_scores.append(score)
    
    return sum(token_scores) / len(token_scores) if token_scores else 0.0


def compute_word_score_substitution(soft_list, word_offset, ref_word, vocab_size, tokenizer, alpha=0.5):

    word, start_idx, end_idx, hyp_token_ids = word_offset  # FIX: Unpack 4 values
    
    ref_token_ids = tokenizer.text_to_ids(ref_word)
    
    num_tokens = min(len(ref_token_ids), end_idx - start_idx + 1)
    
    if num_tokens == 0:
        return 0.0
    
    token_scores = []
    for i in range(num_tokens):
        tok_idx = start_idx + i
        if tok_idx >= len(soft_list):
            continue
        
        posterior = soft_list[tok_idx]  
        ground_truth_idx = ref_token_ids[i]  
        
        score = compute_token_level_score(posterior, ground_truth_idx, vocab_size, alpha)
        token_scores.append(score)
    
    return sum(token_scores) / len(token_scores) if token_scores else 0.0


def compute_ground_truth_scores(
    references, HYP, uncollapsed_HYP, word_ops_list, ref_j_list, hyp_j_list,
    word_offset_lists, batch_soft, tokenizer, vocab_size, alpha=0.5
):

    word_score_list = []
    
    for m in range(len(word_ops_list)):
        soft_list = batch_soft[m]  
        word_offset_list = word_offset_lists[m]
        word_scores = []
        
        offset_idx = 0
        
        for i in range(len(word_ops_list[m])):
            op = word_ops_list[m][i]
            
            if op == 'D':
                continue
            
            if offset_idx >= len(word_offset_list):
                word_scores.append(0.0)
                continue
            
            if op == 'I':
                word_scores.append(0.0)
                offset_idx += 1
                
            elif op == 'S':
                score = compute_word_score_substitution(
                    soft_list,
                    word_offset_list[offset_idx],
                    ref_j_list[m][i],  # Reference word
                    vocab_size,
                    tokenizer,
                    alpha
                )
                word_scores.append(score)
                offset_idx += 1
            
            elif op == 'C':
                score = compute_word_score_correct(
                    soft_list,
                    word_offset_list[offset_idx],
                    vocab_size,
                    tokenizer,
                    alpha
                )
                word_scores.append(score)
                offset_idx += 1
        
        word_score_list.append(word_scores)
    
    return word_score_list
