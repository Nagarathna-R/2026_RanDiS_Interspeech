# utils.py
import os
import copy
import string

import torch
import torch.nn.functional as F
import jiwer

def fetch_word_ops(REF, HYP):

    REF = [r.upper() for r in REF]
    HYP = [h.upper() for h in HYP]

    lines = jiwer.visualize_alignment(
        jiwer.process_words(REF, HYP),
        show_measures=False,
        skip_correct=False
    ).split('\n')

    word_ops_list = []
    ref_j_list = []
    hyp_j_list = []

    actual_batch_size = len(REF)
  
    j = 1  
    k = 2  

    for i in range(actual_batch_size):
        ref_line_idx = j + (5 * i)
        hyp_line_idx = k + (5 * i)

        if ref_line_idx >= len(lines) or hyp_line_idx >= len(lines):
            break

        ref_align = lines[ref_line_idx][5:] if len(lines[ref_line_idx]) > 5 else ''
        hyp_align = lines[hyp_line_idx][5:] if len(lines[hyp_line_idx]) > 5 else ''

        ref_j = ref_align.split()
        hyp_j = hyp_align.split()

        ref_j_list.append(ref_j)
        hyp_j_list.append(hyp_j)

        word_ops = []
        max_len = max(len(ref_j), len(hyp_j))
        for idx in range(max_len):
            ref_word = ref_j[idx] if idx < len(ref_j) else '*'
            hyp_word = hyp_j[idx] if idx < len(hyp_j) else '*'

            if ref_word == hyp_word:
                word_ops.append('C')  
            elif '*' in ref_word:
                word_ops.append('I')  
            elif '*' in hyp_word:
                word_ops.append('D') 
            else:
                word_ops.append('S')  
              
        word_ops_list.append(word_ops)

    return word_ops_list, ref_j_list, hyp_j_list

def setup_decoding(asr_model):

    from omegaconf import OmegaConf, open_dict, DictConfig

    decoding_cfg = copy.deepcopy(asr_model.cfg.decoding)
    with open_dict(decoding_cfg):
        decoding_cfg.strategy = "greedy"
        decoding_cfg.preserve_alignments = True
        decoding_cfg.compute_timestamps = True

        decoding_cfg.greedy.use_cuda_graph_decoder = False
        decoding_cfg.greedy.loop_labels = False

        if 'confidence_cfg' not in decoding_cfg:
            decoding_cfg.confidence_cfg = DictConfig({})
        decoding_cfg.confidence_cfg.preserve_token_confidence = False
        decoding_cfg.confidence_cfg.preserve_word_confidence = False
        decoding_cfg.confidence_cfg.preserve_frame_confidence = False
        decoding_cfg.confidence_cfg.exclude_blank = False

    asr_model.change_decoding_strategy(decoding_cfg)
  

def rnnt_forward_with_emissions(asr_model, input_signal, input_signal_length):

    device = input_signal.device

    with torch.no_grad():
        enc_outs, enc_lengths = asr_model.encoder(
            audio_signal=input_signal,
            length=input_signal_length,
        )  
        decoder_result = asr_model.decoding.rnnt_decoder_predictions_tensor(
            enc_outs, enc_lengths, return_hypotheses=True
        )

        if isinstance(decoder_result, tuple):
            hypotheses = decoder_result[0]
        else:
            hypotheses = decoder_result

        if not isinstance(hypotheses, list):
            hypotheses = [hypotheses]

        enc_outs_proj = asr_model.joint.enc(enc_outs.permute(0, 2, 1))

    decoded_texts = []
    timesteps_lists = []
    Du_lists = []
    softmax_lists = []
    token_ids_lists = []

    for hyp in hypotheses:
        decoded_text = hyp.text
        decoded_text = decoded_text.translate(str.maketrans('', '', string.punctuation))
        decoded_text = decoded_text.strip()

        token_ids = [int(t.item()) for t in hyp.y_sequence]
        timesteps = hyp.timestamp['timestep']

        Du_raw = hyp.decoder_debug_tensors
        if len(Du_raw) > len(token_ids):
            Du_raw = Du_raw[:len(token_ids)]

        Du = [t.squeeze().reshape(640).to(device) for t in Du_raw]

        b = len(decoded_texts)

        softmax_list = []
        for tu, du in zip(timesteps, Du):
            enc_p = enc_outs_proj[b, tu]                                   
            dec_p = asr_model.joint.pred(du.unsqueeze(0)).squeeze(0)      
            logits = asr_model.joint.joint_net(enc_p + dec_p)               
            softmax_list.append(torch.softmax(logits, dim=-1))

        decoded_texts.append(decoded_text)
        timesteps_lists.append(timesteps)
        Du_lists.append(Du)
        softmax_lists.append(softmax_list)
        token_ids_lists.append(token_ids)

    return enc_outs_proj, enc_lengths, decoded_texts, timesteps_lists, \
           Du_lists, softmax_lists, token_ids_lists, hypotheses


def apply_specaugment_if_training(spec, training=True, freq_masks=2, time_masks=10,
                                   freq_width=27, time_width=100):

    if not training:
        return spec

    B, F, T = spec.shape
    spec = spec.clone()

    for _ in range(freq_masks):
        f = torch.randint(0, min(freq_width, F), (1,)).item()
        f0 = torch.randint(0, max(1, F - f), (1,)).item()
        spec[:, f0:f0 + f, :] = 0

    for _ in range(time_masks):
        t = torch.randint(0, min(time_width, T), (1,)).item()
        t0 = torch.randint(0, max(1, T - t), (1,)).item()
        spec[:, :, t0:t0 + t] = 0

    return spec


def get_embeddings(k, timesteps_list, enc_outs_proj):

    T = enc_outs_proj.shape[0]
    windows = []
    for tu in timesteps_list:
        start = max(0, tu - k)
        end = min(T, tu + k + 1)
        windows.append(enc_outs_proj[start:end])
    return windows


def extract_acoustic_features(enc_windows, Du_list):

    features = []
    with torch.no_grad():
        for enc_window, Du in zip(enc_windows, Du_list):
            scores = torch.matmul(enc_window, Du.unsqueeze(1))  
            weights = F.softmax(scores, dim=0)                 
            weighted = enc_window * weights                      
            flat = weighted.flatten()                           

            if flat.shape[0] < 1920:
                padding = torch.zeros(1920 - flat.shape[0], device=flat.device, dtype=flat.dtype)
                flat = torch.cat([flat, padding], dim=0)

            feat = torch.cat([flat, Du], dim=0) 
            features.append(feat)
    return features

def map_tokens_to_words_from_timestamps(hyp):

    timesteps = hyp.timestamp['timestep']
    word_info = hyp.timestamp['word']
    token_ids = hyp.y_sequence

    word_offsets = []

    for word_idx, word_data in enumerate(word_info):
        word = word_data['word']
        start_frame = word_data['start_offset']
        end_frame = word_data['end_offset']

        token_indices = [
            tok_idx for tok_idx, frame in enumerate(timesteps)
            if start_frame <= frame <= end_frame
        ]

        if token_indices:
            start_tok_idx = token_indices[0]
            end_tok_idx = token_indices[-1]
            segment_ids = token_ids[start_tok_idx:end_tok_idx + 1]
            word_offsets.append((word, start_tok_idx, end_tok_idx, segment_ids))

    return word_offsets


def extract_features_for_words(batch_acoustic_features, word_offset_lists):

    input_stack = []

    for m, word_offsets in enumerate(word_offset_lists):
        token_feats = batch_acoustic_features[m] 

        if token_feats.numel() == 0:
            continue

        for word_idx, (_, start_idx, end_idx, _) in enumerate(word_offsets):
            if start_idx >= token_feats.shape[0] or end_idx >= token_feats.shape[0]:
                print(f"  SKIP word {word_idx} in sample {m}: "
                      f"start={start_idx}, end={end_idx}, num_tokens={token_feats.shape[0]}")
                continue

            word_feat = token_feats[start_idx:end_idx + 1].mean(dim=0)  
            input_stack.append(word_feat)

    if input_stack:
        return torch.stack(input_stack)

    return torch.empty((0, 2560))


def save_checkpoint_confid(model, optimizer, valid_loss, epoch, checkpoint_path):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    torch.save({
        'epoch': epoch,
        'valid_loss': valid_loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
    print(f"  Checkpoint saved: {checkpoint_path}")


def load_checkpoint_confid(model, optimizer, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    print(f"  Loaded checkpoint: {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['valid_loss']:.6f}")

    return checkpoint['epoch'], checkpoint['valid_loss']
