# utils.py
import jiwer

def fetch_word_ops(REF, HYP, batch_size):
  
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


def map_tokens_to_words(token_ids, tokenizer):
  
    if not token_ids:
        return [], []

    word_offsets = []
    words = []
    current_word_start = 0
    current_word_tokens = []

    for i, tid in enumerate(token_ids):
        token_text = tokenizer.ids_to_text([tid])

        if token_text.startswith(' ') or token_text.startswith('\u2581'):
            if current_word_tokens:
                word_text = tokenizer.ids_to_text(current_word_tokens).strip()
                if word_text:
                    word_offsets.append((current_word_start, i))
                    words.append(word_text)

            current_word_start = i
            current_word_tokens = [tid]
        else:
            current_word_tokens.append(tid)

    if current_word_tokens:
        word_text = tokenizer.ids_to_text(current_word_tokens).strip()
        if word_text:
            word_offsets.append((current_word_start, len(token_ids)))
            words.append(word_text)

    return word_offsets, words
