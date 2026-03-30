import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import argparse
import os

from config.config import Config
from data.loader import FinancialDataLoader, MultimodalFeatureExtractor
from models.diffusion import DiffusionWorldModel
from models.objective import ObjectiveConditionalDiffusion, InvestmentObjective
from models.trainer import DiffWorldFinanceTrainer, DiffWorldFinanceInference, BacktestEngine
from trading.strategy import StrategySelector


class DiffWorldFinance:
    """DiffWorldFinance 主系统"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = config.training.device
        
        # 初始化模型
        self.diffusion_model = DiffusionWorldModel(
            feature_dim=config.model.feature_dim,
            condition_dim=config.model.condition_dim,
            num_steps=config.model.num_steps
        )
        
        self.objective_model = ObjectiveConditionalDiffusion(
            feature_dim=config.model.feature_dim,
            objective_dim=config.model.objective_dim,
            hidden_dim=config.model.hidden_dim
        )
        
        # 初始化训练器和推理引擎
        self.trainer = DiffWorldFinanceTrainer(self.diffusion_model, device=self.device)
        self.inference = DiffWorldFinanceInference(
            self.diffusion_model, 
            self.objective_model,
            device=self.device
        )
        
        # 初始化回测引擎
        self.backtest_engine = BacktestEngine(config.trading.initial_capital)
    
    def prepare_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """准备数据"""
        print("Loading market data...")
        data_loader = FinancialDataLoader(
            symbols=self.config.data.symbols,
            start_date=self.config.data.start_date,
            end_date=self.config.data.end_date
        )
        
        market_data = data_loader.load_market_data()
        
        # 处理第一个符号的数据
        symbol = self.config.data.symbols[0]
        df = market_data[symbol]
        df = data_loader.add_technical_indicators(df)
        
        # 提取多模态特征
        financial_features = MultimodalFeatureExtractor.extract_financial_features(df)
        trading_features = MultimodalFeatureExtractor.extract_trading_features(df)
        combined_features = MultimodalFeatureExtractor.combine_modalities(
            financial_features, trading_features
        )
        
        prices = df['Close'].values
        
        return combined_features, prices, df
    
    def train(self, features: np.ndarray):
        """训练模型"""
        print("Preparing training data...")
        
        # 创建数据集
        x_data = torch.from_numpy(features).float()
        condition_data = torch.randn(len(features), self.config.model.condition_dim)
        
        dataset = torch.utils.data.TensorDataset(x_data, condition_data)
        train_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True
        )
        
        print("Starting training...")
        self.trainer.train(train_loader, num_epochs=self.config.training.num_epochs)
    
    def backtest_all_strategies(self, features: np.ndarray, prices: np.ndarray) -> Dict:
        """回测所有策略"""
        print("Running backtest for all strategies...")
        
        strategies = StrategySelector.get_all_strategies(
            initial_capital=self.config.trading.initial_capital
        )
        
        results = self.backtest_engine.compare_strategies(strategies, features, prices)
        
        return results
    
    def generate_investment_signals(self, current_state: np.ndarray) -> Dict:
        """生成投资信号"""
        print("Generating investment signals...")
        
        objectives = [
            InvestmentObjective.PROFIT_MAXIMIZE.value,
            InvestmentObjective.HIGH_FREQ_DOUBLE.value,
            InvestmentObjective.FULL_POSITION_BOTTOM.value,
            InvestmentObjective.SHORT_AT_PEAK.value,
        ]
        
        signals = {}
        for objective in objectives:
            signal_data = self.inference.generate_trading_signals(
                current_state, objective, num_samples=50
            )
            signals[objective] = signal_data
        
        return signals
    
    def predict_market_trajectory(self, current_state: np.ndarray, 
                                 objective: str, num_steps: int = 10) -> np.ndarray:
        """预测市场轨迹"""
        print(f"Predicting market trajectory for objective: {objective}")
        
        trajectory = self.inference.predict_market_trajectory(
            current_state, objective, num_steps=num_steps
        )
        
        return trajectory
    
    def run_pipeline(self):
        """运行完整管道"""
        print("=" * 60)
        print("DiffWorldFinance - Multi-modal Causal World Model")
        print("=" * 60)
        
        # 1. 准备数据
        features, prices, df = self.prepare_data()
        print(f"Data shape: {features.shape}")
        print(f"Price range: {prices.min():.2f} - {prices.max():.2f}")
        
        # 2. 训练模型
        self.train(features)
        
        # 3. 回测策略
        backtest_results = self.backtest_all_strategies(features, prices)
        
        print("\n" + "=" * 60)
        print("Backtest Results")
        print("=" * 60)
        for strategy_name, results in backtest_results.items():
            print(f"\n{strategy_name}:")
            print(f"  Total Return: {results['total_return']:.2%}")
            print(f"  Max Drawdown: {results['max_drawdown']:.2%}")
            print(f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}")
            print(f"  Number of Trades: {len(results['trades'])}")
        
        # 4. 生成投资信号
        current_state = features[-1]
        signals = self.generate_investment_signals(current_state)
        
        print("\n" + "=" * 60)
        print("Investment Signals")
        print("=" * 60)
        for objective, signal_data in signals.items():
            print(f"\n{objective}:")
            print(f"  Mean: {signal_data['mean']}")
            print(f"  Std: {signal_data['std']}")
        
        # 5. 预测市场轨迹
        for objective in [InvestmentObjective.PROFIT_MAXIMIZE.value,
                         InvestmentObjective.SHORT_AT_PEAK.value]:
            trajectory = self.predict_market_trajectory(current_state, objective, num_steps=10)
            print(f"\nTrajectory for {objective}: {trajectory.shape}")
        
        return backtest_results, signals


def main():
    parser = argparse.ArgumentParser(description='DiffWorldFinance')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                       help='Path to config file')
    parser.add_argument('--mode', type=str, default='pipeline',
                       choices=['pipeline', 'train', 'backtest', 'inference'],
                       help='Running mode')
    
    args = parser.parse_args()
    
    # 加载配置
    config = Config.from_yaml(args.config)
    
    # 创建系统
    system = DiffWorldFinance(config)
    
    # 运行管道
    if args.mode == 'pipeline':
        system.run_pipeline()
    elif args.mode == 'train':
        features, _, _ = system.prepare_data()
        system.train(features)
    elif args.mode == 'backtest':
        features, prices, _ = system.prepare_data()
        results = system.backtest_all_strategies(features, prices)
        print(results)
    elif args.mode == 'inference':
        features, _, _ = system.prepare_data()
        current_state = features[-1]
        signals = system.generate_investment_signals(current_state)
        print(signals)


if __name__ == '__main__':
    main()

