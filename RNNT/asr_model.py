from nemo.collections.asr.models import EncDecRNNTBPEModel

def load_asr_model(model_path, device='cuda'):

    asr_model = EncDecRNNTBPEModel.restore_from(restore_path=model_path)

    asr_model.freeze()
    asr_model = asr_model.to(device)
    asr_model.eval()

    vocab = asr_model.joint.vocabulary
    vocab_size = len(vocab)  
    
    print(f"Loaded RNN-T ASR model from: {model_path}")
    print(f"Tokenizer type: BPE")
    print(f"New vocab size: {vocab_size}")
    
    return asr_model, vocab_size
