import torch
import torch.nn as nn
import torch.nn.functional as F




class ResidualBlock(nn.Module):
    def __init__(self,in_channels,hidden_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, stride=1)
        )

    def forward(self,x):
        return x + self.block(x)
    
class Encoder(nn.Module):
    def __init__(self,in_channels,hidden_channels,num_res_layers):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, hidden_channels//2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels//2, hidden_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1)
        ]
        for _ in range(num_res_layers):
            layers.append(ResidualBlock(hidden_channels,hidden_channels))
        self.model = nn.Sequential(*layers)

    def forward(self,x):
        return self.model(x)
    

class Decoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_res_layers):
        super().__init__()
        layers = []
        
        layers.append(nn.Conv2d(in_channels, hidden_channels, 3, stride=1, padding=1))

        for _ in range(num_res_layers):
            layers.append(ResidualBlock(hidden_channels, hidden_channels))
        
        layers.append(nn.ReLU())
        layers.append(nn.ConvTranspose2d(hidden_channels, hidden_channels // 2, 4, stride=2, padding=1))
        
        layers.append(nn.ReLU())
        layers.append(nn.ConvTranspose2d(hidden_channels // 2, 3, 4, stride=2, padding=1))
        
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)