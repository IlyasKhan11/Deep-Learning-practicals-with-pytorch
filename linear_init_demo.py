import torch
from torch import nn
import torch.nn.init as init

torch.manual_seed(42)

print("Example 1: nn.Linear + Xavier (Glorot)")
layer = nn.Linear(1,1)
init.xavier_uniform_(layer.weight)
init.zeros_(layer.bias)
print("layer.weight:", layer.weight.data)
print("layer.bias:", layer.bias.data)

print("\nExample 2: Custom model parameters + normal init")
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(1))
        self.bias = nn.Parameter(torch.randn(1))
    def forward(self,x):
        return self.weights * x + self.bias

m = LinearModel()
init.normal_(m.weights, mean=0.0, std=0.1)
init.constant_(m.bias, 0.0)
print("m.weights:", m.weights.data)
print("m.bias:", m.bias.data)

print("\nExample 3: Apply init to nn.Module using .apply (Kaiming for ReLU)")
def init_fn(mod):
    if isinstance(mod, nn.Linear):
        init.kaiming_normal_(mod.weight, nonlinearity='relu')
        if mod.bias is not None:
            init.zeros_(mod.bias)

model2 = nn.Sequential(nn.Linear(1,16), nn.ReLU(), nn.Linear(16,1))
model2.apply(init_fn)
print("model2[0].weight mean/std:", model2[0].weight.mean().item(), model2[0].weight.std().item())

print("\nExample 4: Using uniform init for Parameters")
p = nn.Parameter(torch.empty(2,3))
init.uniform_(p, a=-0.5, b=0.5)
print("p:", p.data)
