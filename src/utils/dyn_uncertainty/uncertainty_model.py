import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.dyn_uncertainty.mapping_utils import compute_dino_regularization_loss


class MLPNetwork(nn.Module):
    def __init__(self, input_dim: int = 384, hidden_dim: int = 64, output_dim: int = 1, 
                 net_depth: int = 2, net_activation=F.relu, weight_init: str = 'he_uniform', decrease_dim=False):
        super(MLPNetwork, self).__init__()
        
        # Initialize MLP layers
        self.layers = nn.ModuleList()
        current_dim = input_dim
        for i in range(net_depth):
            if decrease_dim:
                out_dim = hidden_dim
            else:
                out_dim = hidden_dim
            dense_layer = nn.Linear(current_dim, out_dim)
            
            # Apply weight initialization
            if weight_init == 'he_uniform':
                nn.init.kaiming_uniform_(dense_layer.weight, nonlinearity='relu')
            elif weight_init == 'xavier_uniform':
                nn.init.xavier_uniform_(dense_layer.weight)
            else:
                raise NotImplementedError(f"Unknown Weight initialization method {weight_init}")

            self.layers.append(dense_layer)
            current_dim = out_dim
        
        self.output_layer_input_dim = current_dim
        # Initialize output layer
        self.output_layer = nn.Linear(self.output_layer_input_dim, output_dim)
        nn.init.kaiming_uniform_(self.output_layer.weight, nonlinearity='relu')
        
        # Set activation function
        self.net_activation = net_activation
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get input dimensions
        H, W, C = x.shape[-3:]
        input_with_batch_dim = True
        
        # Add batch dimension if not present
        if len(x.shape) == 3:
            input_with_batch_dim = False
            x = x.unsqueeze(0)
            batch_size = 1
        else:
            batch_size = x.shape[0]

        # Flatten input for MLP
        x = x.view(-1, x.size()[-1])
        
        # Pass through MLP layers
        for layer in self.layers:
            x = layer(x)
            x = self.net_activation(x)

        # Pass through output layer and apply softplus activation
        x = self.output_layer(x)
        x = self.softplus(x)

        # Reshape output to original dimensions
        if input_with_batch_dim:
            x = x.view(batch_size, H, W)
        else:
            x = x.view(H, W)

        return x

def generate_uncertainty_mlp(n_features: int):
    # Create and return the shared-backbone uncertainty model.
    # network = EMAUncertaintyModel(input_dim=n_features).cuda()
    network = FirstPrinciplesUncertaintyModel(input_dim=n_features).cuda()
    return network






class FirstPrinciplesUncertaintyModel(nn.Module):  
    def __init__(self, input_dim=384):
        super().__init__()
        self.net_fast = MLPNetwork(input_dim=input_dim, net_depth=2)

    def forward(self, x):
        u_fast = self.net_fast(x)
        return u_fast, None





class LoRATrackerNet(nn.Module):
    """
    Tracker-side uncertainty network using Low-Rank Adaptation (LoRA).
    Stores frozen base MLP weights as registered GPU buffers (synced in-place
    via sync_base_weights without copy.deepcopy) and merges
    W_eff = W_base + (B @ A) * scaling once per layer before the pixel GEMM.
    """
    def __init__(self, base_net: nn.Module, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.rank = rank
        self.scaling = alpha / rank
        self.num_layers = len(base_net.layers)
        self.net_activation = base_net.net_activation

        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()

        for i, layer in enumerate(base_net.layers):
            self.register_buffer(f"base_w_{i}", layer.weight.detach().clone())
            self.register_buffer(f"base_b_{i}", layer.bias.detach().clone())
            self.lora_A.append(nn.Parameter(torch.zeros(rank, layer.in_features)))
            self.lora_B.append(nn.Parameter(torch.zeros(layer.out_features, rank)))

        self.register_buffer("base_out_w", base_net.output_layer.weight.detach().clone())
        self.register_buffer("base_out_b", base_net.output_layer.bias.detach().clone())
        self.lora_out_A = nn.Parameter(torch.zeros(rank, base_net.output_layer.in_features))
        self.lora_out_B = nn.Parameter(torch.zeros(base_net.output_layer.out_features, rank))

        for a in self.lora_A:
            nn.init.kaiming_normal_(a, mode='fan_in', nonlinearity='linear')
        for b in self.lora_B:
            nn.init.zeros_(b)

        nn.init.kaiming_normal_(self.lora_out_A, mode='fan_in', nonlinearity='linear')
        nn.init.zeros_(self.lora_out_B)

        self.softplus = nn.Softplus()

    @torch.no_grad()
    def sync_base_weights(self, base_net: nn.Module) -> None:
        for i, layer in enumerate(base_net.layers):
            getattr(self, f"base_w_{i}").copy_(layer.weight)
            getattr(self, f"base_b_{i}").copy_(layer.bias)
        self.base_out_w.copy_(base_net.output_layer.weight)
        self.base_out_b.copy_(base_net.output_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        has_batch = (x.dim() == 4)
        if not has_batch:
            x = x.unsqueeze(0)
        B, H, W, C = x.shape
        x = x.reshape(-1, C)

        for i in range(self.num_layers):
            base_w = getattr(self, f"base_w_{i}")
            base_b = getattr(self, f"base_b_{i}")
            w_eff = base_w + (self.lora_B[i] @ self.lora_A[i]) * self.scaling
            x = F.linear(x, w_eff, base_b)
            x = self.net_activation(x)

        w_out_eff = self.base_out_w + (self.lora_out_B @ self.lora_out_A) * self.scaling
        x = F.linear(x, w_out_eff, self.base_out_b)
        x = self.softplus(x)

        return x.view(B, H, W) if has_batch else x.view(H, W)

class SmallTrackerMLP(nn.Module):
    """
    A standalone MLP used to ablate the LoRATrackerNet.
    It has roughly the same parameter count (~3.1k) as the rank-8 LoRA matrices
    to ensure a fair ablation study.
    """
    def __init__(self, input_dim: int = 384, hidden_dim: int = 8, output_dim: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        self.softplus = nn.Softplus()
        
        # Initialization
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        has_batch = (x.dim() == 4)
        if not has_batch:
            x = x.unsqueeze(0)
        B, H, W, C = x.shape
        x = x.reshape(-1, C)
        
        x = self.net(x)
        x = self.softplus(x)
        
        return x.view(B, H, W) if has_batch else x.view(H, W)
