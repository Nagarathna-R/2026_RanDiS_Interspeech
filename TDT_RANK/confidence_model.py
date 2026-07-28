import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch

class CEMModel(nn.Module):
    def __init__(self, input_dim=2560, hidden_dim=512, num_layers=1):
        super(CEMModel, self).__init__()

        self.lstm1 = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, bidirectional=True)

        self.lstm2 = nn.LSTM(hidden_dim * 2, hidden_dim, num_layers, batch_first=True, bidirectional=True)

        self.fc = nn.Linear(hidden_dim * 2, 1)  

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, lengths=None):

        if lengths is None:
            batch_size = x.shape[0]
            x = x.unsqueeze(1) 
            lengths = torch.ones(batch_size, dtype=torch.long, device=x.device)
        
        x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        
        x, _ = self.lstm1(x)
        
        x, _ = self.lstm2(x)
        
        x, _ = pad_packed_sequence(x, batch_first=True)
        
        x = self.fc(x).squeeze(-1) 
        
        if x.shape[1] == 1:
            x = x.squeeze(1)
        
        return self.sigmoid(x)
        

def create_confidence_model(model_type, input_dim, hidden_dim, device):
    model = CEMModel(input_dim=input_dim, hidden_dim=hidden_dim)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    return model
