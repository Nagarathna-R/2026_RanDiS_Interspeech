import torch
from nemo.collections.asr.models import EncDecMultiTaskModel


def load_asr_model(model_path, device='cuda'):

    asr_model = EncDecMultiTaskModel.restore_from(restore_path=model_path)

    asr_model.freeze()
    asr_model = asr_model.to(device)
    asr_model.eval()

    vocab_size = asr_model.cfg.head.num_classes  

    print(f"Loaded AED ASR model from: {model_path}")
    print(f"Tokenizer type: {asr_model.cfg.tokenizer.type}")  
    print(f"Vocab size: {vocab_size}")

    return asr_model, vocab_size

asr, size = load_asr_model("canary-1b-flash.nemo")
