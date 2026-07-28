import torch.nn as nn

class CEMModel(nn.Module):
    def __init__(self, input_dim=3072, hidden_dim=256, dropout=0.0):
        super(CEMModel, self).__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.output_layer = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_logits=False):
        x = self.fc(x)
        if x.size(0) > 1:
            x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output_layer(x)
        x = x.squeeze(-1)
        if return_logits:
            return x
        return self.sigmoid(x).clamp(min=0.001, max=0.999)


def create_confidence_model(model_type, input_dim, hidden_dim, device, dropout=0.0):
    model = CEMModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Regularization: dropout={dropout}, BatchNorm=ON")
    return model
