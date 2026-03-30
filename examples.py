"""
DiffWorldFinance - 使用示例和教程

这个脚本展示了如何使用 DiffWorldFinance 系统进行多模态金融投资建模。
"""

import numpy as np
import torch
from system import DiffWorldFinanceSystem
from data.loader import FinancialDataLoader, MultimodalFeatureExtractor
from data.multimodal import (
    MultimodalFinancialFeatureExtractor,
    MultimodalTradingFeatureExtractor,
    CrossModalityFusionLayer
)
from trading.derivatives import OptionTradingStrategy, FuturesTradingStrategy
from models.inference import PortfolioOptimizer, RiskManagementEngine


def example_1_basic_usage():
    """示例 1: 基本使用"""
    print("\n" + "=" * 80)
    print("Example 1: Basic Usage")
    print("=" * 80 + "\n")
    
    # 创建系统
    system = DiffWorldFinanceSystem('config/default.yaml')
    
    # 运行完整管道
    results = system.run_full_pipeline()
    
    print("Pipeline completed successfully!")
    return results


def example_2_multimodal_features():
    """示例 2: 多模态特征提取"""
    print("\n" + "=" * 80)
    print("Example 2: Multimodal Feature Extraction")
    print("=" * 80 + "\n")
    
    # 加载数据
    data_loader = FinancialDataLoader(
        symbols=['AAPL'],
        start_date='2023-01-01',
        end_date='2024-01-01'
    )
    
    market_data = data_loader.load_market_data()
    df = market_data['AAPL']
    df = data_loader.add_technical_indicators(df)
    
    # 提取股票特征
    stock_features = MultimodalFinancialFeatureExtractor.extract_stock_features(df)
    print(f"Stock features shape: {stock_features.shape}")
    
    # 提取交易特征
    trading_features = MultimodalTradingFeatureExtractor.extract_equity_trading_features(df)
    print(f"Trading features shape: {trading_features.shape}")
    
    # 融合特征
    fused_features = CrossModalityFusionLayer.fuse_all_modalities(
        {'stock': stock_features},
        {'equity_trading': trading_features}
    )
    print(f"Fused features shape: {fused_features.shape}")
    
    return fused_features


def example_3_option_strategies():
    """示例 3: 期权策略"""
    print("\n" + "=" * 80)
    print("Example 3: Option Trading Strategies")
    print("=" * 80 + "\n")
    
    strategy = OptionTradingStrategy(initial_capital=100000)
    
    # 备兑看涨期权
    covered_call = strategy.covered_call_strategy(
        stock_price=150.0,
        strike=155.0,
        premium=2.5,
        shares=100
    )
    print("Covered Call Strategy:")
    print(f"  Max Profit: ${covered_call['max_profit']:.2f}")
    print(f"  Max Loss: ${covered_call['max_loss']:.2f}")
    
    # 保护性看跌期权
    protective_put = strategy.protective_put_strategy(
        stock_price=150.0,
        strike=145.0,
        premium=2.0,
        shares=100
    )
    print("\nProtective Put Strategy:")
    print(f"  Max Profit: Unlimited")
    print(f"  Max Loss: ${protective_put['max_loss']:.2f}")
    
    # 牛市看涨价差
    bull_call = strategy.bull_call_spread(
        stock_price=150.0,
        long_strike=150.0,
        short_strike=155.0,
        long_premium=3.0,
        short_premium=1.0
    )
    print("\nBull Call Spread:")
    print(f"  Max Profit: ${bull_call['max_profit']:.2f}")
    print(f"  Max Loss: ${bull_call['max_loss']:.2f}")
    
    return {'covered_call': covered_call, 'protective_put': protective_put, 'bull_call': bull_call}


def example_4_futures_strategies():
    """示例 4: 期货策略"""
    print("\n" + "=" * 80)
    print("Example 4: Futures Trading Strategies")
    print("=" * 80 + "\n")
    
    strategy = FuturesTradingStrategy(initial_capital=100000, contract_size=100)
    
    # 趋势跟踪
    signal = strategy.trend_following(
        price=4500.0,
        ma_short=4510.0,
        ma_long=4480.0
    )
    print(f"Trend Following Signal: {signal}")
    
    # 均值回归
    signal = strategy.mean_reversion(
        price=4500.0,
        mean=4520.0,
        std=50.0,
        threshold=2.0
    )
    print(f"Mean Reversion Signal: {signal}")
    
    # 日历价差
    spread = strategy.calendar_spread(
        near_price=4500.0,
        far_price=4520.0,
        spread_threshold=15.0
    )
    print(f"Calendar Spread Signal: {spread['signal']}")
    
    # 执行头寸
    result = strategy.execute_position('LONG', 4500.0, quantity=1)
    print(f"Position Execution: {result}")
    
    return strategy


def example_5_portfolio_optimization():
    """示例 5: 投资组合优化"""
    print("\n" + "=" * 80)
    print("Example 5: Portfolio Optimization")
    print("=" * 80 + "\n")
    
    optimizer = PortfolioOptimizer()
    
    # 生成示例数据
    n_assets = 5
    expected_returns = np.array([0.08, 0.10, 0.12, 0.09, 0.11])
    cov_matrix = np.array([
        [0.04, 0.01, 0.02, 0.01, 0.01],
        [0.01, 0.05, 0.02, 0.01, 0.02],
        [0.02, 0.02, 0.06, 0.02, 0.02],
        [0.01, 0.01, 0.02, 0.04, 0.01],
        [0.01, 0.02, 0.02, 0.01, 0.05],
    ])
    
    # 均值-方差优化
    mv_result = optimizer.mean_variance_optimization(expected_returns, cov_matrix)
    print("Mean-Variance Optimization:")
    print(f"  Weights: {mv_result['weights']}")
    print(f"  Expected Return: {mv_result['expected_return']:.2%}")
    print(f"  Std Dev: {mv_result['std_dev']:.2%}")
    print(f"  Sharpe Ratio: {mv_result['sharpe_ratio']:.4f}")
    
    # 风险平价优化
    rp_result = optimizer.risk_parity_optimization(cov_matrix)
    print("\nRisk Parity Optimization:")
    print(f"  Weights: {rp_result['weights']}")
    print(f"  Std Dev: {rp_result['std_dev']:.2%}")
    
    return {'mv': mv_result, 'rp': rp_result}


def example_6_risk_management():
    """示例 6: 风险管理"""
    print("\n" + "=" * 80)
    print("Example 6: Risk Management")
    print("=" * 80 + "\n")
    
    risk_manager = RiskManagementEngine()
    
    # 生成示例收益率
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 252)
    equity_curve = np.cumprod(1 + returns) * 100000
    
    # 计算风险指标
    var_95 = risk_manager.calculate_var(returns, 0.95)
    cvar_95 = risk_manager.calculate_cvar(returns, 0.95)
    max_dd = risk_manager.calculate_max_drawdown(equity_curve)
    sortino = risk_manager.calculate_sortino_ratio(returns)
    
    print(f"Value at Risk (95%): {var_95:.4f}")
    print(f"Conditional VaR (95%): {cvar_95:.4f}")
    print(f"Max Drawdown: {max_dd:.2%}")
    print(f"Sortino Ratio: {sortino:.4f}")
    
    # 头寸规模计算
    position_size = risk_manager.position_sizing(
        account_equity=100000,
        risk_per_trade=0.02,
        stop_loss_pct=0.05
    )
    print(f"\nPosition Size (2% risk, 5% stop loss): ${position_size:.2f}")
    
    # Kelly 准则
    kelly_pct = risk_manager.kelly_criterion(
        win_rate=0.55,
        avg_win=0.02,
        avg_loss=-0.01
    )
    print(f"Kelly Criterion: {kelly_pct:.2%}")
    
    return {
        'var_95': var_95,
        'cvar_95': cvar_95,
        'max_dd': max_dd,
        'sortino': sortino,
    }


def example_7_objective_aware_inference():
    """示例 7: 目的性推理"""
    print("\n" + "=" * 80)
    print("Example 7: Objective-Aware Inference")
    print("=" * 80 + "\n")
    
    system = DiffWorldFinanceSystem('config/default.yaml')
    
    # 生成示例市场状态
    market_state = np.random.randn(10)
    
    # 盈利最大化推理
    profit_max = system.inference_engine.infer_profit_maximize(market_state)
    print("Profit Maximization:")
    print(f"  Confidence: {profit_max['confidence']:.4f}")
    print(f"  Optimal Action: {profit_max['optimal_action']}")
    
    # 高频翻倍推理
    high_freq = system.inference_engine.infer_high_freq_double(market_state)
    print("\nHigh Frequency Double:")
    print(f"  Best Opportunities: {high_freq['best_opportunities']}")
    
    # 满融满仓抄底推理
    bottom = system.inference_engine.infer_full_position_bottom(market_state)
    print("\nFull Position Bottom:")
    print(f"  Average Bottom Score: {bottom['average_bottom_score']:.4f}")
    print(f"  Best Bottom Picks: {bottom['best_bottom_picks']}")
    
    # 高点做空推理
    short = system.inference_engine.infer_short_at_peak(market_state)
    print("\nShort at Peak:")
    print(f"  Average Peak Score: {short['average_peak_score']:.4f}")
    print(f"  Best Short Picks: {short['best_short_picks']}")
    
    return {
        'profit_max': profit_max,
        'high_freq': high_freq,
        'bottom': bottom,
        'short': short,
    }


def main():
    """运行所有示例"""
    print("\n" + "=" * 80)
    print("DiffWorldFinance - Complete Examples and Tutorials")
    print("=" * 80)
    
    # 运行示例
    try:
        # 示例 2: 多模态特征
        example_2_multimodal_features()
        
        # 示例 3: 期权策略
        example_3_option_strategies()
        
        # 示例 4: 期货策略
        example_4_futures_strategies()
        
        # 示例 5: 投资组合优化
        example_5_portfolio_optimization()
        
        # 示例 6: 风险管理
        example_6_risk_management()
        
        # 示例 7: 目的性推理
        example_7_objective_aware_inference()
        
        # 示例 1: 基本使用（最后运行，因为需要下载数据）
        # example_1_basic_usage()
        
        print("\n" + "=" * 80)
        print("All examples completed successfully!")
        print("=" * 80 + "\n")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

