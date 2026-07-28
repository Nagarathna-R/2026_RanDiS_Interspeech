# asr_model.py - TDT version (fixed vocab handling)

import torch
import nemo.collections.asr as nemo_asr
from copy import deepcopy

def load_asr_model(model_path="nvidia/parakeet-tdt-0.6b-v2", device='cuda'):

    asr_model = nemo_asr.models.ASRModel.from_pretrained(model_path)

    asr_model.freeze()
    asr_model = asr_model.to(device)
    asr_model.eval()

    raw_vocab = asr_model.tokenizer.vocab          
    vocab = deepcopy(list(raw_vocab))               
    vocab_size = len(vocab)

    print(f"Loaded TDT ASR model from: {model_path}")
    print(f"Tokenizer type: {type(asr_model.tokenizer).__name__}")
    print(f"Vocabulary size: {vocab_size}")

    return asr_model, vocab_size, vocab
