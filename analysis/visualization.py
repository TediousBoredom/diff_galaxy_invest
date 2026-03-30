import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import networkx as nx


class VisualizationEngine:
    """可视化引擎"""
    
    @staticmethod
    def plot_equity_curve(equity_curve: np.ndarray, strategy_name: str = "Strategy"):
        """绘制权益曲线"""
        plt.figure(figsize=(12, 6))
        plt.plot(equity_curve, linewidth=2, label=strategy_name)
        plt.xlabel('Time Steps')
        plt.ylabel('Equity ($)')
        plt.title(f'Equity Curve - {strategy_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        return plt
    
    @staticmethod
    def plot_strategy_comparison(results: Dict[str, Dict]) -> plt.Figure:
        """比较多个策略"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        strategies = list(results.keys())
        returns = [results[s]['total_return'] for s in strategies]
        sharpe_ratios = [results[s]['sharpe_ratio'] for s in strategies]
        max_drawdowns = [results[s]['max_drawdown'] for s in strategies]
        num_trades = [len(results[s]['trades']) for s in strategies]
        
        # 总收益
        axes[0, 0].bar(strategies, returns, color='steelblue')
        axes[0, 0].set_title('Total Return')
        axes[0, 0].set_ylabel('Return (%)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 夏普比率
        axes[0, 1].bar(strategies, sharpe_ratios, color='green')
        axes[0, 1].set_title('Sharpe Ratio')
        axes[0, 1].set_ylabel('Sharpe Ratio')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 最大回撤
        axes[1, 0].bar(strategies, max_drawdowns, color='red')
        axes[1, 0].set_title('Max Drawdown')
        axes[1, 0].set_ylabel('Drawdown (%)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 交易数量
        axes[1, 1].bar(strategies, num_trades, color='orange')
        axes[1, 1].set_title('Number of Trades')
        axes[1, 1].set_ylabel('Trades')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_causal_graph(causal_matrix: np.ndarray, variable_names: List[str] = None):
        """绘制因果图"""
        if variable_names is None:
            variable_names = [f'Var_{i}' for i in range(len(causal_matrix))]
        
        # 创建有向图
        G = nx.DiGraph()
        
        # 添加节点
        for i, name in enumerate(variable_names):
            G.add_node(name)
        
        # 添加边
        for i in range(len(causal_matrix)):
            for j in range(len(causal_matrix)):
                if causal_matrix[i, j] > 0.5:
                    G.add_edge(variable_names[i], variable_names[j], 
                             weight=causal_matrix[i, j])
        
        # 绘制
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=1500)
        nx.draw_networkx_labels(G, pos, font_size=10)
        nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, 
                              arrowsize=20, arrowstyle='->')
        
        plt.title('Causal Graph')
        plt.axis('off')
        plt.tight_layout()
        return plt
    
    @staticmethod
    def plot_market_regimes(regime_probs: np.ndarray, regime_names: List[str] = None):
        """绘制市场制度"""
        if regime_names is None:
            regime_names = [f'Regime_{i}' for i in range(regime_probs.shape[1])]
        
        plt.figure(figsize=(12, 6))
        
        for i, regime in enumerate(regime_names):
            plt.plot(regime_probs[:, i], label=regime, linewidth=2)
        
        plt.xlabel('Time Steps')
        plt.ylabel('Probability')
        plt.title('Market Regimes Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        return plt
    
    @staticmethod
    def plot_objective_distributions(signals: Dict[str, Dict]) -> plt.Figure:
        """绘制目标分布"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, (objective, signal_data) in enumerate(signals.items()):
            mean = signal_data['mean']
            std = signal_data['std']
            
            axes[idx].errorbar(range(len(mean)), mean, yerr=std, fmt='o-', capsize=5)
            axes[idx].set_title(f'{objective}')
            axes[idx].set_ylabel('Value')
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


class AnalysisEngine:
    """分析引擎"""
    
    @staticmethod
    def calculate_performance_metrics(equity_curve: np.ndarray) -> Dict:
        """计算性能指标"""
        returns = np.diff(equity_curve) / equity_curve[:-1]
        
        # 总收益
        total_return = (equity_curve[-1] - equity_curve[0]) / equity_curve[0]
        
        # 年化收益
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        
        # 波动率
        volatility = np.std(returns) * np.sqrt(252)
        
        # 夏普比率
        sharpe_ratio = annual_return / (volatility + 1e-8)
        
        # 最大回撤
        cummax = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - cummax) / cummax
        max_drawdown = np.min(drawdown)
        
        # 卡玛比率
        calmar_ratio = annual_return / (abs(max_drawdown) + 1e-8)
        
        # 胜率
        win_rate = np.sum(returns > 0) / len(returns)
        
        # 盈亏比
        avg_win = np.mean(returns[returns > 0]) if np.sum(returns > 0) > 0 else 0
        avg_loss = np.mean(returns[returns < 0]) if np.sum(returns < 0) > 0 else 0
        profit_factor = abs(avg_win / (avg_loss + 1e-8)) if avg_loss != 0 else 0
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
        }
    
    @staticmethod
    def analyze_causal_structure(causal_matrix: np.ndarray, 
                                variable_names: List[str] = None) -> Dict:
        """分析因果结构"""
        if variable_names is None:
            variable_names = [f'Var_{i}' for i in range(len(causal_matrix))]
        
        # 入度和出度
        in_degree = np.sum(causal_matrix, axis=0)
        out_degree = np.sum(causal_matrix, axis=1)
        
        # 因果强度
        causal_strength = np.sum(causal_matrix)
        
        # 最强因果关系
        max_idx = np.unravel_index(np.argmax(causal_matrix), causal_matrix.shape)
        strongest_causal = (variable_names[max_idx[0]], variable_names[max_idx[1]], 
                           causal_matrix[max_idx])
        
        return {
            'in_degree': dict(zip(variable_names, in_degree)),
            'out_degree': dict(zip(variable_names, out_degree)),
            'causal_strength': causal_strength,
            'strongest_causal': strongest_causal,
        }
    
    @staticmethod
    def analyze_regime_transitions(regime_probs: np.ndarray, 
                                  regime_names: List[str] = None) -> Dict:
        """分析制度转换"""
        if regime_names is None:
            regime_names = [f'Regime_{i}' for i in range(regime_probs.shape[1])]
        
        # 当前制度
        current_regime = regime_names[np.argmax(regime_probs[-1])]
        
        # 制度持续时间
        regime_sequence = np.argmax(regime_probs, axis=1)
        regime_durations = {}
        
        current_regime_idx = regime_sequence[0]
        duration = 1
        
        for i in range(1, len(regime_sequence)):
            if regime_sequence[i] == current_regime_idx:
                duration += 1
            else:
                regime_name = regime_names[current_regime_idx]
                if regime_name not in regime_durations:
                    regime_durations[regime_name] = []
                regime_durations[regime_name].append(duration)
                current_regime_idx = regime_sequence[i]
                duration = 1
        
        # 平均制度持续时间
        avg_durations = {regime: np.mean(durations) 
                        for regime, durations in regime_durations.items()}
        
        return {
            'current_regime': current_regime,
            'regime_durations': regime_durations,
            'avg_durations': avg_durations,
        }
    
    @staticmethod
    def generate_report(backtest_results: Dict, causal_analysis: Dict,
                       regime_analysis: Dict) -> str:
        """生成分析报告"""
        report = "=" * 60 + "\n"
        report += "DiffWorldFinance Analysis Report\n"
        report += "=" * 60 + "\n\n"
        
        # 回测结果
        report += "Backtest Results:\n"
        report += "-" * 40 + "\n"
        for strategy, results in backtest_results.items():
            report += f"\n{strategy}:\n"
            report += f"  Total Return: {results['total_return']:.2%}\n"
            report += f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}\n"
            report += f"  Max Drawdown: {results['max_drawdown']:.2%}\n"
        
        # 因果分析
        report += "\n\nCausal Analysis:\n"
        report += "-" * 40 + "\n"
        report += f"Causal Strength: {causal_analysis['causal_strength']:.4f}\n"
        report += f"Strongest Causal: {causal_analysis['strongest_causal']}\n"
        
        # 制度分析
        report += "\n\nRegime Analysis:\n"
        report += "-" * 40 + "\n"
        report += f"Current Regime: {regime_analysis['current_regime']}\n"
        report += f"Average Durations: {regime_analysis['avg_durations']}\n"
        
        return report

