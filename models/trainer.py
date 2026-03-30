import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Tuple, Dict, List
import tqdm


class DiffWorldFinanceTrainer:
    """DiffWorldFinance 训练器"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm.tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch_idx, (x_0, condition) in enumerate(pbar):
            x_0 = x_0.to(self.device)
            condition = condition.to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            noise_pred, noise = self.model(x_0, condition)
            
            # 计算损失
            loss = nn.MSELoss()(noise_pred, noise)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        self.scheduler.step()
        
        return avg_loss
    
    def train(self, train_loader: DataLoader, num_epochs: int = 100):
        """完整训练循环"""
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            avg_loss = self.train_epoch(train_loader, epoch)
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_checkpoint(f'best_model.pt')
            
            print(f"Epoch {epoch}: Loss = {avg_loss:.6f}")
    
    def save_checkpoint(self, path: str):
        """保存检查点"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


class DiffWorldFinanceInference:
    """DiffWorldFinance 推理引擎"""
    
    def __init__(self, diffusion_model: nn.Module, objective_model: nn.Module, 
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.diffusion_model = diffusion_model.to(device)
        self.objective_model = objective_model.to(device)
        self.device = device
    
    @torch.no_grad()
    def predict_market_trajectory(self, current_state: np.ndarray, 
                                  objective: str, num_steps: int = 10) -> np.ndarray:
        """预测市场轨迹"""
        x = torch.from_numpy(current_state).float().unsqueeze(0).to(self.device)
        
        # 编码目标
        objective_embedding = self.objective_model.encode_objective(objective, intensity=1.0)
        
        trajectories = [current_state]
        
        for _ in range(num_steps):
            # 生成条件
            condition = self.objective_model(x, objective_embedding)
            
            # 采样下一步
            next_state = self.diffusion_model.sample(condition, x.shape)
            
            trajectories.append(next_state.cpu().numpy()[0])
            x = next_state
        
        return np.array(trajectories)
    
    @torch.no_grad()
    def generate_trading_signals(self, market_state: np.ndarray, 
                                objective: str, num_samples: int = 10) -> Dict[str, np.ndarray]:
        """生成交易信号"""
        x = torch.from_numpy(market_state).float().unsqueeze(0).to(self.device)
        
        # 编码目标
        objective_embedding = self.objective_model.encode_objective(objective, intensity=1.0)
        
        # 生成多个样本
        samples = self.objective_model.sample(x, objective_embedding, num_samples)
        
        return {
            'samples': samples.cpu().numpy(),
            'mean': samples.mean(dim=0).cpu().numpy(),
            'std': samples.std(dim=0).cpu().numpy(),
        }
    
    @torch.no_grad()
    def evaluate_objective_distribution(self, market_state: np.ndarray, 
                                       objectives: List[str]) -> Dict[str, np.ndarray]:
        """评估不同目标下的分布"""
        results = {}
        
        for objective in objectives:
            signals = self.generate_trading_signals(market_state, objective, num_samples=100)
            results[objective] = signals
        
        return results


class BacktestEngine:
    """回测引擎"""
    
    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.results = {}
    
    def backtest_strategy(self, strategy, market_data: np.ndarray, 
                         prices: np.ndarray) -> Dict:
        """回测策略"""
        results = {
            'trades': [],
            'equity_curve': [self.initial_capital],
            'returns': [],
            'max_drawdown': 0.0,
            'sharpe_ratio': 0.0,
        }
        
        for i in range(len(market_data)):
            signal = strategy.calculate_signal(market_data[i])
            strategy.execute_trade(signal, prices[i])
            
            # 计算权益
            current_equity = strategy.current_capital
            if strategy.position > 0:
                current_equity += strategy.position * prices[i]
            
            results['equity_curve'].append(current_equity)
        
        # 计算指标
        equity_curve = np.array(results['equity_curve'])
        returns = np.diff(equity_curve) / equity_curve[:-1]
        results['returns'] = returns
        
        # 最大回撤
        cummax = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - cummax) / cummax
        results['max_drawdown'] = np.min(drawdown)
        
        # 夏普比率
        if len(returns) > 0:
            results['sharpe_ratio'] = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
        
        results['total_return'] = (equity_curve[-1] - self.initial_capital) / self.initial_capital
        results['trades'] = strategy.trades
        
        return results
    
    def compare_strategies(self, strategies: Dict, market_data: np.ndarray, 
                          prices: np.ndarray) -> Dict:
        """比较多个策略"""
        comparison = {}
        
        for name, strategy in strategies.items():
            comparison[name] = self.backtest_strategy(strategy, market_data, prices)
        
        return comparison

