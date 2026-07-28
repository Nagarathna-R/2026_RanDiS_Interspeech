import torch
import nemo.collections.asr as nemo_asr
import copy


def load_asr_model(model_path, device='cuda'):
    
    asr_model = nemo_asr.models.EncDecCTCModel.restore_from(restore_path=model_path)
    
    asr_model.freeze()
    asr_model = asr_model.to(device)
    asr_model.eval()
    
    vocab = copy.deepcopy(asr_model.decoder.vocabulary)
    vocab.append('@')  
    
    print(f"Loaded ASR model from: {model_path}")
    print(f"Vocabulary size: {len(vocab)} (including blank '@')")
    
    return asr_model, vocab
