import yaml
from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class DataConfig:
    """数据配置"""
    symbols: list = None
    start_date: str = "2023-01-01"
    end_date: str = "2024-01-01"
    lookback_window: int = 60
    
    def __post_init__(self):
        if self.symbols is None:
            self.symbols = ["AAPL", "MSFT", "GOOGL"]


@dataclass
class ModelConfig:
    """模型配置"""
    feature_dim: int = 10
    condition_dim: int = 64
    hidden_dim: int = 128
    num_steps: int = 1000
    objective_dim: int = 64


@dataclass
class TrainingConfig:
    """训练配置"""
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-3
    device: str = "cuda"
    checkpoint_dir: str = "./checkpoints"


@dataclass
class TradingConfig:
    """交易配置"""
    initial_capital: float = 100000.0
    strategies: list = None
    
    def __post_init__(self):
        if self.strategies is None:
            self.strategies = [
                "profit_maximize",
                "high_freq_double",
                "full_position_bottom",
                "short_at_peak"
            ]


@dataclass
class Config:
    """主配置"""
    data: DataConfig = None
    model: ModelConfig = None
    training: TrainingConfig = None
    trading: TradingConfig = None
    
    def __post_init__(self):
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.trading is None:
            self.trading = TradingConfig()
    
    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        """从 YAML 文件加载配置"""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            data=DataConfig(**config_dict.get('data', {})),
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            trading=TradingConfig(**config_dict.get('trading', {})),
        )
    
    def to_yaml(self, path: str):
        """保存配置到 YAML 文件"""
        config_dict = {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'trading': self.trading.__dict__,
        }
        
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)

