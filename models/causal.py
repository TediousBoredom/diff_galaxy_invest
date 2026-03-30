import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, List


class CausalGraphLearner(nn.Module):
    """因果图学习器 - 学习金融变量间的因果关系"""
    
    def __init__(self, num_variables: int, hidden_dim: int = 128):
        super().__init__()
        self.num_variables = num_variables
        
        # 因果图学习网络
        self.graph_learner = nn.Sequential(
            nn.Linear(num_variables, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_variables * num_variables)
        )
        
        # 稀疏性约束
        self.sparsity_weight = 0.01
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """学习因果图"""
        batch_size = x.shape[0]
        
        # 学习邻接矩阵
        adj_matrix = self.graph_learner(x)
        adj_matrix = adj_matrix.reshape(batch_size, self.num_variables, self.num_variables)
        
        # 应用稀疏性约束
        adj_matrix = torch.sigmoid(adj_matrix)
        
        return adj_matrix
    
    def get_causal_structure(self, x: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
        """获取因果结构"""
        adj_matrix = self.forward(x)
        causal_structure = (adj_matrix > threshold).float()
        return causal_structure.detach().cpu().numpy()


class TemporalCausalModel(nn.Module):
    """时间因果模型 - 建模具有时间因果结构的市场动态"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256, num_lags: int = 5):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_lags = num_lags
        
        # 因果图学习
        self.causal_graph_learner = CausalGraphLearner(feature_dim, hidden_dim)
        
        # 时间动态编码器
        self.temporal_encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 因果推理网络
        self.causal_reasoner = nn.Sequential(
            nn.Linear(hidden_dim + feature_dim * feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, x_sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播"""
        batch_size, seq_len, feature_dim = x_sequence.shape
        
        # 学习因果图
        last_x = x_sequence[:, -1, :]
        causal_matrix = self.causal_graph_learner(last_x)
        
        # 时间编码
        lstm_out, (hidden, cell) = self.temporal_encoder(x_sequence)
        
        # 因果推理
        causal_matrix_flat = causal_matrix.reshape(batch_size, -1)
        combined = torch.cat([hidden[-1], causal_matrix_flat], dim=-1)
        next_pred = self.causal_reasoner(combined)
        
        return next_pred, causal_matrix


class MarketDynamicsModel(nn.Module):
    """市场动态模型 - 建模市场的多尺度动态"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 短期动态（高频）
        self.short_term_dynamics = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # 中期动态（中频）
        self.medium_term_dynamics = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # 长期动态（低频）
        self.long_term_dynamics = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # 动态融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播"""
        short_term = self.short_term_dynamics(x)
        medium_term = self.medium_term_dynamics(x)
        long_term = self.long_term_dynamics(x)
        
        # 融合多尺度动态
        combined = torch.cat([short_term, medium_term, long_term], dim=-1)
        fused = self.fusion_net(combined)
        
        return fused, short_term, medium_term, long_term


class RegimeDetector(nn.Module):
    """市场制度检测器 - 检测市场的不同制度"""
    
    def __init__(self, feature_dim: int, num_regimes: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.num_regimes = num_regimes
        
        # 制度编码器
        self.regime_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_regimes)
        )
        
        # 制度特定的动态模型
        self.regime_dynamics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, feature_dim)
            )
            for _ in range(num_regimes)
        ])
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播"""
        # 检测当前制度
        regime_logits = self.regime_encoder(x)
        regime_probs = torch.softmax(regime_logits, dim=-1)
        
        # 应用制度特定的动态
        regime_predictions = []
        for i, dynamics in enumerate(self.regime_dynamics):
            pred = dynamics(x)
            regime_predictions.append(pred)
        
        regime_predictions = torch.stack(regime_predictions, dim=1)
        
        # 加权平均
        weighted_pred = (regime_predictions * regime_probs.unsqueeze(-1)).sum(dim=1)
        
        return weighted_pred, regime_probs


class CausalWorldModel(nn.Module):
    """完整的因果世界模型"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256, num_regimes: int = 4):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 时间因果模型
        self.temporal_causal = TemporalCausalModel(feature_dim, hidden_dim)
        
        # 市场动态模型
        self.market_dynamics = MarketDynamicsModel(feature_dim, hidden_dim)
        
        # 制度检测器
        self.regime_detector = RegimeDetector(feature_dim, num_regimes, hidden_dim)
        
        # 融合网络
        self.fusion_net = nn.Sequential(
            nn.Linear(feature_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, x_sequence: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播"""
        batch_size = x_sequence.shape[0]
        last_x = x_sequence[:, -1, :]
        
        # 时间因果预测
        temporal_pred, causal_matrix = self.temporal_causal(x_sequence)
        
        # 市场动态预测
        dynamics_pred, short_term, medium_term, long_term = self.market_dynamics(last_x)
        
        # 制度检测
        regime_pred, regime_probs = self.regime_detector(last_x)
        
        # 融合所有预测
        combined = torch.cat([temporal_pred, dynamics_pred, regime_pred], dim=-1)
        final_pred = self.fusion_net(combined)
        
        return {
            'prediction': final_pred,
            'temporal_pred': temporal_pred,
            'dynamics_pred': dynamics_pred,
            'regime_pred': regime_pred,
            'causal_matrix': causal_matrix,
            'regime_probs': regime_probs,
            'short_term': short_term,
            'medium_term': medium_term,
            'long_term': long_term,
        }


class CausalInferenceEngine:
    """因果推理引擎"""
    
    @staticmethod
    def identify_causal_paths(causal_matrix: np.ndarray, 
                             source: int, target: int) -> List[List[int]]:
        """识别因果路径"""
        paths = []
        
        def dfs(current, target, path):
            if current == target:
                paths.append(path)
                return
            
            for next_node in range(len(causal_matrix)):
                if causal_matrix[current, next_node] > 0.5 and next_node not in path:
                    dfs(next_node, target, path + [next_node])
        
        dfs(source, target, [source])
        return paths
    
    @staticmethod
    def estimate_causal_effect(x_before: np.ndarray, x_after: np.ndarray,
                              intervention: np.ndarray) -> float:
        """估计因果效应"""
        effect = np.mean(x_after - x_before)
        return effect
    
    @staticmethod
    def counterfactual_prediction(model: nn.Module, x: torch.Tensor,
                                 intervention: torch.Tensor) -> torch.Tensor:
        """反事实预测"""
        x_intervened = x.clone()
        x_intervened = x_intervened + intervention
        
        with torch.no_grad():
            pred = model(x_intervened.unsqueeze(1))
        
        return pred

