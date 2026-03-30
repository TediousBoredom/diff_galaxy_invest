import torch
import torch.nn as nn
import numpy as np
from enum import Enum
from typing import Dict, Tuple


class InvestmentObjective(Enum):
    """投资目标枚举"""
    PROFIT_MAXIMIZE = "profit_maximize"      # 盈利最大化
    HIGH_FREQ_DOUBLE = "high_freq_double"    # 高频翻倍
    FULL_POSITION_BOTTOM = "full_position_bottom"  # 满融满仓抄底
    SHORT_AT_PEAK = "short_at_peak"          # 高点做空


class ObjectiveEncoder(nn.Module):
    """目的性编码器 - 将投资目标编码为条件向量"""
    
    def __init__(self, objective_dim: int = 64):
        super().__init__()
        self.objective_dim = objective_dim
        
        # 每个目标的嵌入
        self.embeddings = nn.ModuleDict({
            InvestmentObjective.PROFIT_MAXIMIZE.value: nn.Sequential(
                nn.Linear(1, objective_dim),
                nn.ReLU(),
                nn.Linear(objective_dim, objective_dim)
            ),
            InvestmentObjective.HIGH_FREQ_DOUBLE.value: nn.Sequential(
                nn.Linear(1, objective_dim),
                nn.ReLU(),
                nn.Linear(objective_dim, objective_dim)
            ),
            InvestmentObjective.FULL_POSITION_BOTTOM.value: nn.Sequential(
                nn.Linear(1, objective_dim),
                nn.ReLU(),
                nn.Linear(objective_dim, objective_dim)
            ),
            InvestmentObjective.SHORT_AT_PEAK.value: nn.Sequential(
                nn.Linear(1, objective_dim),
                nn.ReLU(),
                nn.Linear(objective_dim, objective_dim)
            ),
        })
    
    def forward(self, objective: str, intensity: float = 1.0) -> torch.Tensor:
        """编码目标"""
        intensity_tensor = torch.tensor([[intensity]], dtype=torch.float32)
        return self.embeddings[objective](intensity_tensor)


class CausalWorldModel(nn.Module):
    """因果世界模型 - 建模具有时间因果结构的市场动态"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256, num_lags: int = 5):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_lags = num_lags
        
        # 因果图学习
        self.causal_graph = nn.Sequential(
            nn.Linear(feature_dim * num_lags, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim * feature_dim)
        )
        
        # 时间动态模型
        self.temporal_dynamics = nn.GRU(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 下一步预测
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, x_sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播"""
        batch_size, seq_len, feature_dim = x_sequence.shape
        
        # 学习因果关系
        x_flat = x_sequence.reshape(batch_size, -1)
        causal_matrix = self.causal_graph(x_flat)
        causal_matrix = causal_matrix.reshape(batch_size, feature_dim, feature_dim)
        
        # 时间动态
        gru_out, hidden = self.temporal_dynamics(x_sequence)
        
        # 预测下一步
        last_hidden = hidden[-1]
        last_x = x_sequence[:, -1, :]
        combined = torch.cat([last_hidden, last_x], dim=-1)
        next_pred = self.predictor(combined)
        
        return next_pred, causal_matrix


class ObjectiveConditionalDiffusion(nn.Module):
    """目的性条件扩散模型"""
    
    def __init__(self, feature_dim: int, objective_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.feature_dim = feature_dim
        self.objective_dim = objective_dim
        
        self.objective_encoder = ObjectiveEncoder(objective_dim)
        self.world_model = CausalWorldModel(feature_dim, hidden_dim)
        
        # 目的性条件网络
        self.objective_condition_net = nn.Sequential(
            nn.Linear(objective_dim + feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def encode_objective(self, objective: str, intensity: float = 1.0) -> torch.Tensor:
        """编码投资目标"""
        return self.objective_encoder(objective, intensity)
    
    def forward(self, x: torch.Tensor, objective_embedding: torch.Tensor) -> torch.Tensor:
        """前向传播 - 生成目的性条件"""
        condition = self.objective_condition_net(
            torch.cat([objective_embedding, x], dim=-1)
        )
        return condition


class TargetDistributionModeler(nn.Module):
    """目标分布建模器 - 建模具有特定目标的条件分布"""
    
    def __init__(self, feature_dim: int, objective_dim: int = 64):
        super().__init__()
        
        # 均值网络
        self.mean_net = nn.Sequential(
            nn.Linear(feature_dim + objective_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim)
        )
        
        # 方差网络
        self.var_net = nn.Sequential(
            nn.Linear(feature_dim + objective_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, feature_dim),
            nn.Softplus()
        )
    
    def forward(self, x: torch.Tensor, objective_embedding: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """预测目标分布的均值和方差"""
        combined = torch.cat([x, objective_embedding], dim=-1)
        mean = self.mean_net(combined)
        var = self.var_net(combined)
        return mean, var
    
    def sample(self, x: torch.Tensor, objective_embedding: torch.Tensor, num_samples: int = 1) -> torch.Tensor:
        """从目标分布采样"""
        mean, var = self.forward(x, objective_embedding)
        std = torch.sqrt(var)
        
        samples = []
        for _ in range(num_samples):
            noise = torch.randn_like(mean)
            sample = mean + std * noise
            samples.append(sample)
        
        return torch.stack(samples, dim=1)

