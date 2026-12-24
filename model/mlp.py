import torch
import torch.nn as nn 
from model.weight_loader import Loader

class MLP(nn.Module):
    gate: nn.Linear
    up: nn.Linear
    down: nn.Linear

    act: nn.SiLU

    def __init__(self, hidden_size: int, intermediate_size: int, loader: Loader, prefix: str):
        super().__init__()
        self.act = nn.SiLU()

        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

        gate_proj_weights: torch.Tensor = loader.get_weights(prefix + ".gate_proj.weight")
        up_proj_weights: torch.Tensor = loader.get_weights(prefix + ".up_proj.weight")
        down_proj_weights: torch.Tensor = loader.get_weights(prefix + ".down_proj.weight")
        
        with torch.no_grad():
            self.gate.weight.copy_(gate_proj_weights)
            self.down.weight.copy_(down_proj_weights)
            self.up.weight.copy_(up_proj_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_x = self.gate(x)
        up_x = self.up(x)

        hidden_x = self.act(gate_x) * up_x
        down_x = self.down(hidden_x)

        return down_x
