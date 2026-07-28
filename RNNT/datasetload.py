import torch
import torchaudio
from torch.utils.data import Dataset
import torch.nn as nn
import os


class Dataset_loader(Dataset):
    
    def __init__(self, data_frame):
        
        valid_mask = data_frame.iloc[:, 0].apply(
            lambda p: isinstance(p, str) and p.strip() != '' and os.path.isfile(p)
        )
        n_before = len(data_frame)
        self.data_frame = data_frame[valid_mask].reset_index(drop=True)
        n_dropped = n_before - len(self.data_frame)
        if n_dropped > 0:
            print(f"  Dataset: dropped {n_dropped}/{n_before} rows with invalid audio paths")

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):

        audio_file = str(self.data_frame.iloc[idx, 0]).strip()
        transcript = str(self.data_frame.iloc[idx, 1])

        input_signal, sr = torchaudio.load(audio_file, normalize=True)

        if input_signal.shape[0] > 1:
            input_signal = input_signal.mean(dim=0, keepdim=True)

        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            input_signal = resampler(input_signal)

        input_signal_length = torch.tensor(input_signal.shape[-1], dtype=torch.long)
        
        return input_signal, input_signal_length, transcript


def collate_batch(batch):

    input_signal_list = []
    input_signal_length_list = []
    references = []
    
    for input_signal, input_signal_length, transcript in batch:
        input_signal_list.append(input_signal.squeeze(0))  
        input_signal_length_list.append(input_signal_length)
        references.append(transcript.lower())

    input_signal_list = nn.utils.rnn.pad_sequence(input_signal_list, batch_first=True)
    input_signal_length_list = torch.stack(input_signal_length_list)
    
    return input_signal_list, input_signal_length_list, references
