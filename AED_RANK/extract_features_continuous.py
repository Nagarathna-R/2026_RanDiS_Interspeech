# extract_features_continuous.py
import torch
import pandas as pd
import yaml
import re
from tqdm.auto import tqdm
import os
import logging
import warnings

from datasetload import Dataset_loader, collate_batch
from asr_model import load_asr_model
from ground_truth_scores import compute_ground_truth_scores 
from utils import (
    map_tokens_to_words,
    fetch_word_ops,
)

logging.getLogger('nemo_logger').setLevel(logging.ERROR)
logging.getLogger('nemo').setLevel(logging.ERROR)
warnings.filterwarnings('ignore')


def build_prompt_tokens():
    return [7, 4, 16, 62, 62, 6, 9, 11, 13]


def extract_features_batch(asr_model, preprocessed_signal, preprocessed_length,
                           device, max_decode_steps=256):
    tokenizer = asr_model.tokenizer
    decoder = asr_model.transf_decoder
    eos_id = tokenizer.eos_id if hasattr(tokenizer, 'eos_id') else 3
    prompt_tokens = build_prompt_tokens()

    B = preprocessed_signal.shape[0]

    with torch.no_grad():
        encoded, encoded_len = asr_model.encoder(
            audio_signal=preprocessed_signal, length=preprocessed_length
        )
        encoded = encoded.permute(0, 2, 1)

    cross_attn_outputs = []
    def cross_attn_hook(module, input, output):
        cross_attn_outputs.append(output[0].detach())
    hook_handle = decoder._decoder.layers[3].second_sub_layer.register_forward_hook(cross_attn_hook)

    decoded_texts = []
    token_ids_lists = []
    cem_feature_lists = []
    word_offset_lists = []
    softmax_lists = []

    for b in range(B):
        enc_single = encoded[b:b + 1]
        enc_len_single = encoded_len[b:b + 1]
        max_enc_len = enc_single.size(1)
        enc_mask = torch.arange(max_enc_len, device=device).unsqueeze(0) < enc_len_single.unsqueeze(1)

        decoder_input_ids = torch.tensor([prompt_tokens], dtype=torch.long, device=device)
        sample_token_ids = []
        sample_cem_features = []
        sample_softmax = []

        with torch.no_grad():
            for step in range(max_decode_steps):
                cross_attn_outputs.clear()
                dec_mask = torch.ones((1, decoder_input_ids.size(1)), dtype=torch.bool, device=device)

                decoder_out = decoder(
                    input_ids=decoder_input_ids, decoder_mask=dec_mask,
                    encoder_embeddings=enc_single, encoder_mask=enc_mask,
                )

                d_t = decoder_out[:, -1, :]
                a_t = cross_attn_outputs[0][:, -1, :] if cross_attn_outputs else torch.zeros(1, 1024, device=device)

                if hasattr(asr_model, 'log_softmax'):
                    log_probs = asr_model.log_softmax(hidden_states=decoder_out[:, -1:, :])
                    log_probs = log_probs.squeeze(1)
                    pred_token_id = log_probs.argmax(dim=-1).item()
                    softmax_probs = torch.exp(log_probs).squeeze(0).cpu()
                else:
                    pred_token_id = d_t.argmax(dim=-1).item()
                    softmax_probs = torch.zeros(5248)

                if pred_token_id == eos_id:
                    break

                pred_tensor = torch.tensor([pred_token_id], dtype=torch.long, device=device)
                emb_t = decoder._embedding.token_embedding(pred_tensor)
                cem_feat = torch.cat([a_t, d_t, emb_t], dim=1)

                sample_token_ids.append(pred_token_id)
                sample_cem_features.append(cem_feat.squeeze(0).cpu())
                sample_softmax.append(softmax_probs)

                next_token = torch.tensor([[pred_token_id]], dtype=torch.long, device=device)
                decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=1)

        if sample_token_ids:
            decoded_text = tokenizer.ids_to_text(sample_token_ids)
        else:
            decoded_text = ""
        decoded_text = re.sub(r"[^\w\s]", "", decoded_text).strip()

        word_offsets, _ = map_tokens_to_words(sample_token_ids, tokenizer)

        decoded_texts.append(decoded_text)
        token_ids_lists.append(sample_token_ids)
        cem_feature_lists.append(sample_cem_features)
        word_offset_lists.append(word_offsets)
        softmax_lists.append(sample_softmax)

    hook_handle.remove()
    return decoded_texts, token_ids_lists, cem_feature_lists, word_offset_lists, softmax_lists


def extract_and_save(asr_model, dataloader, tokenizer, vocab_size, device,
                     output_dir, split_name="", alpha=0.5):
    sample_dir = os.path.join(output_dir, split_name.lower())
    os.makedirs(sample_dir, exist_ok=True)

    n_saved = 0
    n_skipped = 0
    n_total = 0
    total_words = 0

    pbar = tqdm(dataloader, desc=f"Extracting {split_name}")
    for batch in pbar:
        input_signal, input_signal_length, references = batch
        input_signal = input_signal.to(device)
        input_signal_length = input_signal_length.to(device)

        preprocessed_signal, preprocessed_length = asr_model.preprocessor(
            input_signal=input_signal, length=input_signal_length.float()
        )

        decoded_texts, token_ids_lists, cem_feature_lists, word_offset_lists, softmax_lists = \
            extract_features_batch(asr_model, preprocessed_signal, preprocessed_length, device)

        valid_indices = [i for i, h in enumerate(decoded_texts)
                         if h and h.strip() and len(token_ids_lists[i]) > 0]

        if len(valid_indices) == 0:
            n_total += len(decoded_texts)
            n_skipped += len(decoded_texts)
            continue

        valid_HYP = [decoded_texts[i] for i in valid_indices]
        valid_refs = [references[i] for i in valid_indices]
        valid_token_ids = [token_ids_lists[i] for i in valid_indices]
        valid_cem_features = [cem_feature_lists[i] for i in valid_indices]
        valid_word_offsets = [word_offset_lists[i] for i in valid_indices]
        valid_softmax = [softmax_lists[i] for i in valid_indices]

        try:
            word_ops_list, ref_j_list, hyp_j_list = fetch_word_ops(valid_refs, valid_HYP, len(valid_HYP))
        except:
            n_total += len(decoded_texts)
            n_skipped += len(decoded_texts)
            continue

        try:
            gt_score_list = compute_ground_truth_scores(
                valid_refs, valid_HYP, None,
                word_ops_list, ref_j_list, hyp_j_list,
                valid_word_offsets, valid_softmax, valid_token_ids,
                tokenizer, vocab_size, alpha
            )
            gt_score_list = [[max(0.0, min(s, 0.999)) for s in scores] for scores in gt_score_list]
        except Exception as e:
            print(f"Error computing GT scores: {e}")
            n_total += len(decoded_texts)
            n_skipped += len(decoded_texts)
            continue

        for i in range(len(valid_HYP)):
            n_total += 1

            features = valid_cem_features[i]
            offsets = valid_word_offsets[i]
            scores = gt_score_list[i] if i < len(gt_score_list) else []
            ops = word_ops_list[i] if i < len(word_ops_list) else []
            softmax = valid_softmax[i]
            ref_words = ref_j_list[i] if i < len(ref_j_list) else []

            if len(features) == 0 or len(scores) == 0:
                n_skipped += 1
                continue

            word_features = []
            word_gt_scores = []

            offset_idx = 0
            for score in scores:
                if offset_idx >= len(offsets):
                    break
                start, end = offsets[offset_idx]
                if start < end and end <= len(features):
                    word_feat = torch.stack(features[start:end]).mean(dim=0)
                    word_features.append(word_feat)
                    word_gt_scores.append(score)
                   
                offset_idx += 1

            if len(word_features) == 0:
                n_skipped += 1
                continue

            total_words += len(word_features)

            sample = {
                'word_features': torch.stack(word_features),
                'word_gt_scores': torch.FloatTensor(word_gt_scores),
                'word_ops': ops,
                'hyp_text': valid_HYP[i],
                'ref_text': valid_refs[i],
                'token_ids': valid_token_ids[i],
                'word_offsets': offsets,
               
            }

            torch.save(sample, os.path.join(sample_dir, f'sample_{n_saved:05d}.pt'))
            n_saved += 1

        n_skipped += len(decoded_texts) - len(valid_indices)
        pbar.set_postfix({'saved': n_saved, 'skipped': n_skipped})

    metadata = {
        'n_total': n_total,
        'n_saved': n_saved,
        'n_skipped': n_skipped,
        'total_words': total_words,
    }
    torch.save(metadata, os.path.join(sample_dir, 'metadata.pt'))

    print(f"\nSaved {split_name}: {sample_dir}/")
    print(f"  Samples: {n_saved}/{n_total} (skipped {n_skipped})")
    print(f"  Total words: {total_words}")


def _make_loader(tsv_path, batch_size=4):
    df = pd.read_csv(tsv_path, sep='\t', header=None)
    loader = torch.utils.data.DataLoader(
        Dataset_loader(df), batch_size=batch_size, shuffle=False,
        collate_fn=collate_batch, drop_last=False, num_workers=4, pin_memory=True
    )
    return loader, len(df)


def main():
    config_file = "config.yaml"
    with open(config_file, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    DEVICE = config['DEVICE']
    asr_checkpoint_path = config['asr_model_path']
    train_dataset = config['train_dataset']
    output_dir = config.get('feature_output_dir_continuous', 'extracted_features_continuous')
    alpha = config.get('alpha', 0.5)

    print("=" * 60)
    print("STAGE 1 (CONTINUOUS): CEM Feature Extraction")
    print("=" * 60)

    asr_model, vocab_size = load_asr_model(asr_checkpoint_path, device=DEVICE)
    tokenizer = asr_model.tokenizer
    print(f"ASR loaded: vocab_size={vocab_size}")

    # Train
    trainloader, n_train = _make_loader(train_dataset)
    print(f"Train samples: {n_train}")
    print(f"\n--- Extracting TRAIN features ---")
    extract_and_save(asr_model, trainloader, tokenizer, vocab_size, DEVICE, output_dir, "train", alpha)

    print("\nFeature extraction complete!")


if __name__ == "__main__":
    main()
