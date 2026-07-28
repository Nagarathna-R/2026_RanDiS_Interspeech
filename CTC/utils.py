import torch
import jiwer
import os
import copy


def fetch_word_ops(REF, HYP, batch_size):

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


def fetch_word_ops_single(REF, HYP):
    lines = jiwer.visualize_alignment(jiwer.process_words(REF, HYP), show_measures=False, skip_correct=False).split('\n')
    
    ref_align = lines[1][5:]
    hyp_align = lines[2][5:]
    
    ref_j = ref_align.split()
    hyp_j = hyp_align.split()
    
    word_ops = []
    for i in range(len(ref_j)):
        if ref_j[i] == hyp_j[i]:
            word_ops.append('C')
        elif '*' in ref_j[i]:
            word_ops.append('I')
        elif '*' in hyp_j[i]:
            word_ops.append('D')
        else:
            word_ops.append('S')
    
    return ref_j, hyp_j, word_ops

def find_pred_ranges(asr_model, with_blank_ids_list, HYP, vocab, uncollapsed_HYP):

    words_list = []
    for i in range(len(HYP)):
        words = HYP[i].split()
        words_list.append(words)

    temp_hyp_list = []
    for j in range(len(with_blank_ids_list)):
        temp_hyp = []
        for i in range(len(with_blank_ids_list[j])):
            temp_hyp.append((vocab[with_blank_ids_list[j][i]], i))
        temp_hyp_list.append(temp_hyp)
     
    col_hyp_list = []
    for j in range(len(temp_hyp_list)):
        col_hyp = []
        for l in range(len(temp_hyp_list[j])):
            if l == 0 or temp_hyp_list[j][l][0] != temp_hyp_list[j][l - 1][0]:
                col_hyp.append(temp_hyp_list[j][l])
        col_hyp_list.append(col_hyp)

    final_hyp_list = []
    for j in range(len(col_hyp_list)):
        temp_hyp = []
        for i in range(len(col_hyp_list[j])):
            if col_hyp_list[j][i][0] != '@':
                temp_hyp.append(col_hyp_list[j][i])
        final_hyp_list.append(temp_hyp)
        
    word_offset_list = []

    for j in range(len(with_blank_ids_list)):
        words = words_list[j]

        if len(words) == 0:
            word_offset_list.append([])
            continue

        if len(final_hyp_list[j]) == 0:
            word_offset_list.append([])
            continue

        k = 0 
        one_word = words[k]
        tokens = []
        iter_idx = 0  
        start_offset = 0
        word_offset = []

        while k < len(words):
            if iter_idx >= len(final_hyp_list[j]):
                break

            tokens.append(final_hyp_list[j][iter_idx][0])

            try:
                decoded = asr_model.decoding.decode_tokens_to_str(tokens)
            except Exception as e:
                iter_idx += 1
                continue

           
            if one_word == decoded:
              
                ext = True
                temp_toks = list(tokens)
                temp_iter = iter_idx

                while ext == True:
                    temp_iter += 1
                    if temp_iter >= len(final_hyp_list[j]):
                        break
                    temp_toks.append(final_hyp_list[j][temp_iter][0])
                    try:
                        if one_word == asr_model.decoding.decode_tokens_to_str(temp_toks):
                            ext = True
                        else:
                            ext = False
                    except Exception as e:
                        ext = False

                iter_idx = temp_iter - 1

                if iter_idx >= len(final_hyp_list[j]):
                    iter_idx = len(final_hyp_list[j]) - 1

                end_offset = final_hyp_list[j][iter_idx][1]

                if start_offset >= len(uncollapsed_HYP[j]):
                    break

                if end_offset >= len(uncollapsed_HYP[j]):
                    end_offset = len(uncollapsed_HYP[j]) - 1

                pipe_word = '|'.join(uncollapsed_HYP[j][start_offset:end_offset + 1])

                word_offset.append((pipe_word, start_offset, end_offset))

                start_offset = end_offset + 1
                k = k + 1

                if k < len(words):
                    one_word = words[k]
                    tokens = []

            iter_idx += 1

        word_offset_list.append(word_offset)

    return word_offset_list

def conformer_forward(asr_model, processed_signal, processed_signal_length, vocab):
    
    blank = len(vocab) - 1  
    unkwn = 0  
    
    encoder_output = asr_model.encoder(
        audio_signal=processed_signal, 
        length=processed_signal_length
    )
    encoded = encoder_output[0] 
    
    if asr_model.decoder.is_adapter_available():
        encoded = encoded.transpose(1, 2) 
        encoded = asr_model.forward_enabled_adapters(encoded)
        encoded = encoded.transpose(1, 2)  
    
    decoder_out = asr_model.decoder.decoder_layers(encoded)  
    
    if asr_model.decoder.temperature != 1.0:
        soft = (decoder_out.transpose(1, 2) / asr_model.decoder.temperature).softmax(dim=-1)
    else:
        soft = decoder_out.transpose(1, 2).softmax(dim=-1) 
    
    greedy_predictions = soft.argmax(dim=-1, keepdim=False) 
    
    HYP = []
    uncollapsed_HYP = []
    with_blank_ids_list = []
    
    for i in range(greedy_predictions.shape[0]):
        with_blank_ids = [label for label in greedy_predictions[i].tolist()]
        with_blank_ids_list.append(with_blank_ids)
        
        greedy_predictions1 = torch.unique_consecutive(greedy_predictions[i], dim=-1)
        
        non_blank_ids = [label for label in greedy_predictions1.tolist() if label != blank]
        non_blank_ids = [label for label in non_blank_ids if label != unkwn]
        
        tokens = asr_model.decoding.decode_ids_to_tokens(non_blank_ids)
        HYP.append(asr_model.decoding.decode_tokens_to_str(tokens))
        
        with_blank_hyp = []
        for idx in with_blank_ids:
            with_blank_hyp.append(vocab[idx])
        uncollapsed_HYP.append(with_blank_hyp)
    
    return encoded, decoder_out, soft, HYP, uncollapsed_HYP, with_blank_ids_list


def extract_features_for_words(encoded, decoder_out, soft, word_offset_list):
    input_stack = []
    
    soft = soft.permute(0, 2, 1)
    
    for i in range(len(word_offset_list)):
        for j in range(len(word_offset_list[i])):
            start_frame = word_offset_list[i][j][1]
            end_frame = word_offset_list[i][j][2]
            frame_indices = list(range(start_frame, end_frame + 1))
            
            encoded_input = encoded[i, :, frame_indices] 
            encoded_input = torch.mean(encoded_input, dim=1, keepdim=False) 
            
            decoder_input = decoder_out[i, :, frame_indices]  
            decoder_input = torch.mean(decoder_input, dim=1, keepdim=False)
            
            soft_input = soft[i, :, frame_indices]  
            soft_input = torch.mean(soft_input, dim=1, keepdim=False)  
            
            confid_input = torch.cat([encoded_input, decoder_input, soft_input], dim=-1)
            input_stack.append(confid_input)
    
    input_stack = torch.stack(input_stack) 
    
    return input_stack


def save_checkpoint_confid(model, optimizer, valid_loss, epoch, checkpoint_path):
    torch.save({
        'epoch': epoch,
        'valid_loss': valid_loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


def load_checkpoint_confid(model, optimizer, checkpoint_path, device):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"Epoch: {checkpoint['epoch']}, Validation Loss: {checkpoint['valid_loss']:.6f}")
    
    return checkpoint['epoch'], checkpoint['valid_loss']