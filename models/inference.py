import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings


class ObjectiveAwareInferenceEngine:
    """目的性推理引擎 - 根据投资目标生成策略"""
    
    def __init__(self, diffusion_model: nn.Module, causal_model: nn.Module,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.diffusion_model = diffusion_model.to(device)
        self.causal_model = causal_model.to(device)
        self.device = device
    
    @torch.no_grad()
    def infer_profit_maximize(self, market_state: np.ndarray, 
                             num_samples: int = 100) -> Dict:
        """推理盈利最大化策略"""
        x = torch.from_numpy(market_state).float().unsqueeze(0).to(self.device)
        
        # 生成多个样本
        samples = []
        for _ in range(num_samples):
            sample = self.diffusion_model.sample(
                torch.randn(1, 64, device=self.device),
                (1, len(market_state))
            )
            samples.append(sample.cpu().numpy())
        
        samples = np.array(samples)
        
        # 计算预期收益
        expected_returns = np.mean(samples, axis=0)
        return_std = np.std(samples, axis=0)
        
        # 夏普比率优化
        sharpe_ratios = expected_returns / (return_std + 1e-8)
        optimal_action = np.argmax(sharpe_ratios)
        
        return {
            'strategy': 'profit_maximize',
            'expected_returns': expected_returns,
            'return_std': return_std,
            'sharpe_ratios': sharpe_ratios,
            'optimal_action': optimal_action,
            'confidence': float(sharpe_ratios[optimal_action]),
        }
    
    @torch.no_grad()
    def infer_high_freq_double(self, market_state: np.ndarray,
                              num_samples: int = 100) -> Dict:
        """推理高频翻倍策略"""
        x = torch.from_numpy(market_state).float().unsqueeze(0).to(self.device)
        
        # 生成高波动率样本
        samples = []
        for _ in range(num_samples):
            sample = self.diffusion_model.sample(
                torch.randn(1, 64, device=self.device),
                (1, len(market_state))
            )
            samples.append(sample.cpu().numpy())
        
        samples = np.array(samples)
        
        # 计算波动率
        volatility = np.std(samples, axis=0)
        
        # 寻找高波动率机会
        high_vol_threshold = np.percentile(volatility, 75)
        high_vol_indices = np.where(volatility > high_vol_threshold)[0]
        
        # 计算翻倍概率
        doubling_prob = np.sum(samples > 2 * market_state, axis=0) / num_samples
        
        return {
            'strategy': 'high_freq_double',
            'volatility': volatility,
            'high_vol_indices': high_vol_indices.tolist(),
            'doubling_probability': doubling_prob,
            'best_opportunities': np.argsort(doubling_prob)[-5:].tolist(),
        }
    
    @torch.no_grad()
    def infer_full_position_bottom(self, market_state: np.ndarray,
                                  num_samples: int = 100) -> Dict:
        """推理满融满仓抄底策略"""
        x = torch.from_numpy(market_state).float().unsqueeze(0).to(self.device)
        
        # 生成样本
        samples = []
        for _ in range(num_samples):
            sample = self.diffusion_model.sample(
                torch.randn(1, 64, device=self.device),
                (1, len(market_state))
            )
            samples.append(sample.cpu().numpy())
        
        samples = np.array(samples)
        
        # 计算反弹概率
        rebound_prob = np.sum(samples > market_state, axis=0) / num_samples
        
        # 计算最大反弹幅度
        max_rebound = np.max(samples, axis=0) - market_state
        
        # 识别底部
        bottom_score = rebound_prob * max_rebound
        
        return {
            'strategy': 'full_position_bottom',
            'rebound_probability': rebound_prob,
            'max_rebound': max_rebound,
            'bottom_score': bottom_score,
            'best_bottom_picks': np.argsort(bottom_score)[-5:].tolist(),
            'average_bottom_score': float(np.mean(bottom_score)),
        }
    
    @torch.no_grad()
    def infer_short_at_peak(self, market_state: np.ndarray,
                           num_samples: int = 100) -> Dict:
        """推理高点做空策略"""
        x = torch.from_numpy(market_state).float().unsqueeze(0).to(self.device)
        
        # 生成样本
        samples = []
        for _ in range(num_samples):
            sample = self.diffusion_model.sample(
                torch.randn(1, 64, device=self.device),
                (1, len(market_state))
            )
            samples.append(sample.cpu().numpy())
        
        samples = np.array(samples)
        
        # 计算下跌概率
        decline_prob = np.sum(samples < market_state, axis=0) / num_samples
        
        # 计算最大下跌幅度
        max_decline = market_state - np.min(samples, axis=0)
        
        # 识别峰值
        peak_score = decline_prob * max_decline
        
        return {
            'strategy': 'short_at_peak',
            'decline_probability': decline_prob,
            'max_decline': max_decline,
            'peak_score': peak_score,
            'best_short_picks': np.argsort(peak_score)[-5:].tolist(),
            'average_peak_score': float(np.mean(peak_score)),
        }


class PortfolioOptimizer:
    """投资组合优化器"""
    
    @staticmethod
    def mean_variance_optimization(expected_returns: np.ndarray,
                                  cov_matrix: np.ndarray,
                                  risk_free_rate: float = 0.02) -> Dict:
        """均值-方差优化"""
        n_assets = len(expected_returns)
        
        # 计算最优权重
        inv_cov = np.linalg.inv(cov_matrix)
        ones = np.ones(n_assets)
        
        numerator = inv_cov @ (expected_returns - risk_free_rate)
        denominator = ones @ numerator
        
        weights = numerator / denominator
        
        # 计算投资组合指标
        portfolio_return = weights @ expected_returns
        portfolio_std = np.sqrt(weights @ cov_matrix @ weights)
        portfolio_sharpe = (portfolio_return - risk_free_rate) / (portfolio_std + 1e-8)
        
        return {
            'weights': weights,
            'expected_return': portfolio_return,
            'std_dev': portfolio_std,
            'sharpe_ratio': portfolio_sharpe,
        }
    
    @staticmethod
    def risk_parity_optimization(cov_matrix: np.ndarray) -> Dict:
        """风险平价优化"""
        n_assets = len(cov_matrix)
        
        # 计算波动率
        volatilities = np.sqrt(np.diag(cov_matrix))
        
        # 风险平价权重
        weights = 1 / volatilities
        weights = weights / np.sum(weights)
        
        portfolio_std = np.sqrt(weights @ cov_matrix @ weights)
        
        return {
            'weights': weights,
            'std_dev': portfolio_std,
        }
    
    @staticmethod
    def black_litterman_optimization(market_cap_weights: np.ndarray,
                                    views: np.ndarray,
                                    view_confidence: np.ndarray,
                                    cov_matrix: np.ndarray) -> Dict:
        """Black-Litterman 优化"""
        n_assets = len(market_cap_weights)
        
        # 隐含收益率
        risk_aversion = 2.5
        implied_returns = risk_aversion * cov_matrix @ market_cap_weights
        
        # 融合观点
        tau = 0.05
        P = np.eye(n_assets)
        Q = views
        Omega = np.diag(view_confidence)
        
        posterior_cov = np.linalg.inv(
            np.linalg.inv(tau * cov_matrix) + P.T @ np.linalg.inv(Omega) @ P
        )
        
        posterior_returns = posterior_cov @ (
            np.linalg.inv(tau * cov_matrix) @ implied_returns +
            P.T @ np.linalg.inv(Omega) @ Q
        )
        
        # 优化权重
        weights = np.linalg.inv(risk_aversion * posterior_cov) @ posterior_returns
        weights = weights / np.sum(weights)
        
        return {
            'weights': weights,
            'posterior_returns': posterior_returns,
            'posterior_cov': posterior_cov,
        }


class RiskManagementEngine:
    """风险管理引擎"""
    
    @staticmethod
    def calculate_var(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """计算风险价值 (VaR)"""
        return np.percentile(returns, (1 - confidence_level) * 100)
    
    @staticmethod
    def calculate_cvar(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """计算条件风险价值 (CVaR)"""
        var = RiskManagementEngine.calculate_var(returns, confidence_level)
        return np.mean(returns[returns <= var])
    
    @staticmethod
    def calculate_max_drawdown(equity_curve: np.ndarray) -> float:
        """计算最大回撤"""
        cummax = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - cummax) / cummax
        return np.min(drawdown)
    
    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, target_return: float = 0.0) -> float:
        """计算 Sortino 比率"""
        excess_returns = returns - target_return
        downside_returns = excess_returns[excess_returns < 0]
        downside_std = np.std(downside_returns)
        
        return np.mean(excess_returns) / (downside_std + 1e-8)
    
    @staticmethod
    def calculate_information_ratio(returns: np.ndarray, benchmark_returns: np.ndarray) -> float:
        """计算信息比率"""
        active_returns = returns - benchmark_returns
        tracking_error = np.std(active_returns)
        
        return np.mean(active_returns) / (tracking_error + 1e-8)
    
    @staticmethod
    def position_sizing(account_equity: float, risk_per_trade: float = 0.02,
                       stop_loss_pct: float = 0.05) -> float:
        """头寸规模计算"""
        risk_amount = account_equity * risk_per_trade
        position_size = risk_amount / stop_loss_pct
        return position_size
    
    @staticmethod
    def kelly_criterion(win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Kelly 准则"""
        if avg_loss == 0:
            return 0
        
        win_loss_ratio = avg_win / abs(avg_loss)
        kelly_pct = (win_rate * win_loss_ratio - (1 - win_rate)) / win_loss_ratio
        
        # 限制在 0-25% 之间
        return np.clip(kelly_pct, 0, 0.25)


class AdaptiveStrategySelector:
    """自适应策略选择器"""
    
    def __init__(self, inference_engine: ObjectiveAwareInferenceEngine):
        self.inference_engine = inference_engine
        self.strategy_performance = {}
    
    def select_strategy(self, market_state: np.ndarray, 
                       market_regime: str = 'normal') -> Dict:
        """根据市场状态选择策略"""
        
        # 运行所有推理
        profit_max = self.inference_engine.infer_profit_maximize(market_state)
        high_freq = self.inference_engine.infer_high_freq_double(market_state)
        bottom = self.inference_engine.infer_full_position_bottom(market_state)
        short = self.inference_engine.infer_short_at_peak(market_state)
        
        # 根据市场制度选择策略
        if market_regime == 'trending_up':
            selected = profit_max
            selected['reason'] = 'Trending up market favors profit maximization'
        elif market_regime == 'trending_down':
            selected = short
            selected['reason'] = 'Trending down market favors shorting'
        elif market_regime == 'volatile':
            selected = high_freq
            selected['reason'] = 'Volatile market favors high frequency trading'
        elif market_regime == 'mean_reversion':
            selected = bottom
            selected['reason'] = 'Mean reversion market favors bottom picking'
        else:
            # 默认选择夏普比率最高的
            strategies = {
                'profit_maximize': profit_max['confidence'],
                'high_freq_double': high_freq['confidence'] if 'confidence' in high_freq else 0,
                'full_position_bottom': bottom['average_bottom_score'],
                'short_at_peak': short['average_peak_score'],
            }
            best_strategy = max(strategies, key=strategies.get)
            selected = locals()[best_strategy.replace('_', '_')]
            selected['reason'] = f'Selected {best_strategy} based on confidence scores'
        
        return selected
    
    def update_performance(self, strategy_name: str, performance: float):
        """更新策略性能"""
        if strategy_name not in self.strategy_performance:
            self.strategy_performance[strategy_name] = []
        self.strategy_performance[strategy_name].append(performance)

