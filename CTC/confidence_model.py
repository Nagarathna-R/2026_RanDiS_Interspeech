# confidence_model.py
import torch
import torch.nn as nn



class LinearConfidence(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(LinearConfidence, self).__init__()
        self.dense1 = nn.Linear(input_dim, hidden_dim)
        
        self.relu = nn.ReLU()
        
        self.dense4 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.dense1(x)
        x = self.relu(x)

        x = self.dense4(x)
        x = self.sigmoid(x)
        return x

class LinearDeepConfidence(nn.Module):
    
    def __init__(self, input_dim, hidden_dim):
        super(LinearDeepConfidence, self).__init__()
        self.dense1 = nn.Linear(input_dim, hidden_dim*4)
        
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(hidden_dim*4, hidden_dim*2)
        self.relu1 = nn.ReLU()
        self.dense3 = nn.Linear(hidden_dim*2, hidden_dim)
        self.relu2 = nn.ReLU()
        
        self.dense4 = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.dense1(x)
        x = self.relu(x)
        x = self.dense2(x)
        x = self.relu1(x)
        x = self.dense3(x)
        x = self.relu2(x)
        x = self.dense4(x)
        x = self.sigmoid(x)
        return x

def create_confidence_model(model_type='linear', input_dim=1124, hidden_dim=256, device='cuda'):
    
    if model_type == 'linear':
        model = LinearConfidence(input_dim=input_dim,  hidden_dim=hidden_dim)
        print(f"Created LINEAR confidence model")
    elif model_type == 'linear_deep':
        model = LinearDeepConfidence(input_dim=input_dim, hidden_dim=hidden_dim)
        print(f"Created DEEP LINEAR confidence model")
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'linear' or 'linear_deep'")
    
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    return model
