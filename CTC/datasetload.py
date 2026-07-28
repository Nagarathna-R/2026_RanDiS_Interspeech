import torch
import torchaudio
from torch.utils.data import Dataset
import torch.nn as nn
import os


class Dataset_loader(Dataset):
    
    def __init__(self, data_frame):
        self.data_frame = data_frame
        self._validate_files()

    def _validate_files(self):
        valid_indices = []
        missing_count = 0
        
        for idx in range(len(self.data_frame)):
            audio_path = self.data_frame.iloc[idx, 0]
            
            if os.path.exists(audio_path):
                valid_indices.append(idx)
            else:
                missing_count += 1
                if missing_count <= 5:
                    print(f"⚠ Missing: {audio_path}")
        
        if missing_count > 0:
            print(f"⚠ {missing_count} files missing. Keeping {len(valid_indices)} valid samples.\n")
            self.data_frame = self.data_frame.iloc[valid_indices].reset_index(drop=True)

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        audio_file = self.data_frame.iloc[idx, 0]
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
        references.append(transcript)
    
    input_signal_list = nn.utils.rnn.pad_sequence(input_signal_list, batch_first=True)
    input_signal_length_list = torch.stack(input_signal_length_list)
    
    return input_signal_list, input_signal_length_list, references
