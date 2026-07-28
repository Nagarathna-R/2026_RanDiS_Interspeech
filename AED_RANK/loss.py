# loss.py
import torch
import torch.nn as nn

class ShrinkageLoss(nn.Module):

    def __init__(self, a=2.0, c=0.5):
        super(ShrinkageLoss, self).__init__()
        self.a = a  
        self.c = c  
    
    def forward(self, output, target):

        l2_criterion = nn.MSELoss(reduction='none')
        l2_loss = l2_criterion(output, target) 
        
        l1_criterion = nn.L1Loss(reduction='mean')
        l1_loss = l1_criterion(output, target)  
        
        shrinkage = 1.0 / (1.0 + torch.exp(self.a * (self.c - l1_loss)))
        
        confidence_weight = torch.exp(output)  
        
        loss = shrinkage * l2_loss * confidence_weight  
        loss = torch.mean(loss)  
        return loss


class MAELoss(nn.Module):

    def __init__(self):
        super(MAELoss, self).__init__()
        self.criterion = nn.L1Loss(reduction='mean')
    
    def forward(self, output, target):
        return self.criterion(output, target)


def create_loss_function(loss_type='shrinkage', a=2.0, c=0.5):
    if loss_type == 'shrinkage':
        criterion = ShrinkageLoss(a=a, c=c)
        print(f"Using Shrinkage Loss with λ={a}, ν={c}")
    elif loss_type == 'mae':
        criterion = MAELoss()
        print("Using MAE Loss")
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
    return criterion
