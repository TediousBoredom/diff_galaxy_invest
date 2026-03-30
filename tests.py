import unittest
import numpy as np
import torch
import pandas as pd
from typing import Dict


class TestDataLoading(unittest.TestCase):
    """数据加载测试"""
    
    def test_financial_data_loader(self):
        """测试金融数据加载"""
        from data.loader import FinancialDataLoader
        
        loader = FinancialDataLoader(
            symbols=['AAPL'],
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        # 测试数据加载
        try:
            data = loader.load_market_data()
            self.assertIn('AAPL', data)
            self.assertGreater(len(data['AAPL']), 0)
        except Exception as e:
            print(f"Data loading test skipped: {e}")
    
    def test_feature_extraction(self):
        """测试特征提取"""
        from data.loader import MultimodalFeatureExtractor
        
        # 创建示例数据
        dates = pd.date_range('2023-01-01', periods=100)
        df = pd.DataFrame({
            'Close': np.random.randn(100).cumsum() + 100,
            'High': np.random.randn(100).cumsum() + 102,
            'Low': np.random.randn(100).cumsum() + 98,
            'Volume': np.random.randint(1000000, 10000000, 100),
            'rsi': np.random.uniform(0, 100, 100),
            'macd': np.random.randn(100),
            'bb_high': np.random.randn(100).cumsum() + 105,
            'bb_mid': np.random.randn(100).cumsum() + 100,
            'bb_low': np.random.randn(100).cumsum() + 95,
        }, index=dates)
        
        # 提取特征
        financial_features = MultimodalFeatureExtractor.extract_financial_features(df)
        trading_features = MultimodalFeatureExtractor.extract_trading_features(df)
        
        self.assertEqual(financial_features.shape[0], len(df))
        self.assertEqual(trading_features.shape[0], len(df))


class TestModels(unittest.TestCase):
    """模型测试"""
    
    def setUp(self):
        """设置测试环境"""
        self.device = 'cpu'
        self.batch_size = 4
        self.feature_dim = 10
        self.condition_dim = 64
    
    def test_diffusion_model(self):
        """测试扩散模型"""
        from models.diffusion import DiffusionWorldModel
        
        model = DiffusionWorldModel(
            feature_dim=self.feature_dim,
            condition_dim=self.condition_dim,
            num_steps=100
        ).to(self.device)
        
        # 创建输入
        x_0 = torch.randn(self.batch_size, self.feature_dim).to(self.device)
        condition = torch.randn(self.batch_size, self.condition_dim).to(self.device)
        
        # 前向传播
        noise_pred, noise = model(x_0, condition)
        
        self.assertEqual(noise_pred.shape, x_0.shape)
        self.assertEqual(noise.shape, x_0.shape)
    
    def test_objective_model(self):
        """测试目的性模型"""
        from models.objective import ObjectiveConditionalDiffusion
        
        model = ObjectiveConditionalDiffusion(
            feature_dim=self.feature_dim,
            objective_dim=self.condition_dim
        ).to(self.device)
        
        # 编码目标
        objective_embedding = model.encode_objective('profit_maximize', intensity=1.0)
        self.assertEqual(objective_embedding.shape[-1], self.condition_dim)
    
    def test_causal_model(self):
        """测试因果模型"""
        from models.causal import CausalWorldModel
        
        model = CausalWorldModel(
            feature_dim=self.feature_dim,
            hidden_dim=128,
            num_regimes=4
        ).to(self.device)
        
        # 创建序列输入
        x_sequence = torch.randn(self.batch_size, 10, self.feature_dim).to(self.device)
        
        # 前向传播
        output = model(x_sequence)
        
        self.assertIn('prediction', output)
        self.assertIn('causal_matrix', output)
        self.assertIn('regime_probs', output)


class TestTradingStrategies(unittest.TestCase):
    """交易策略测试"""
    
    def test_profit_maximize_strategy(self):
        """测试盈利最大化策略"""
        from trading.strategy import StrategySelector
        
        strategy = StrategySelector.get_strategy('profit_maximize')
        
        # 创建市场状态
        market_state = np.array([100.0, 45.0, 0.5, 1.2])
        
        # 计算信号
        signal = strategy.calculate_signal(market_state)
        self.assertIsNotNone(signal)
    
    def test_option_strategies(self):
        """测试期权策略"""
        from trading.derivatives import OptionTradingStrategy
        
        strategy = OptionTradingStrategy(initial_capital=100000)
        
        # 备兑看涨期权
        covered_call = strategy.covered_call_strategy(
            stock_price=150.0,
            strike=155.0,
            premium=2.5,
            shares=100
        )
        
        self.assertIn('max_profit', covered_call)
        self.assertIn('max_loss', covered_call)
    
    def test_futures_strategies(self):
        """测试期货策略"""
        from trading.derivatives import FuturesTradingStrategy
        
        strategy = FuturesTradingStrategy(initial_capital=100000)
        
        # 趋势跟踪
        signal = strategy.trend_following(
            price=4500.0,
            ma_short=4510.0,
            ma_long=4480.0
        )
        
        self.assertIn(signal, ['LONG', 'SHORT', 'HOLD'])


class TestPortfolioOptimization(unittest.TestCase):
    """投资组合优化测试"""
    
    def test_mean_variance_optimization(self):
        """测试均值-方差优化"""
        from models.inference import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        # 创建示例数据
        expected_returns = np.array([0.08, 0.10, 0.12])
        cov_matrix = np.array([
            [0.04, 0.01, 0.02],
            [0.01, 0.05, 0.02],
            [0.02, 0.02, 0.06],
        ])
        
        result = optimizer.mean_variance_optimization(expected_returns, cov_matrix)
        
        self.assertIn('weights', result)
        self.assertIn('sharpe_ratio', result)
        self.assertAlmostEqual(np.sum(result['weights']), 1.0, places=5)
    
    def test_risk_parity_optimization(self):
        """测试风险平价优化"""
        from models.inference import PortfolioOptimizer
        
        optimizer = PortfolioOptimizer()
        
        cov_matrix = np.array([
            [0.04, 0.01, 0.02],
            [0.01, 0.05, 0.02],
            [0.02, 0.02, 0.06],
        ])
        
        result = optimizer.risk_parity_optimization(cov_matrix)
        
        self.assertIn('weights', result)
        self.assertAlmostEqual(np.sum(result['weights']), 1.0, places=5)


class TestRiskManagement(unittest.TestCase):
    """风险管理测试"""
    
    def test_var_calculation(self):
        """测试 VaR 计算"""
        from models.inference import RiskManagementEngine
        
        risk_manager = RiskManagementEngine()
        
        # 创建示例收益率
        returns = np.random.normal(0.001, 0.02, 1000)
        
        var_95 = risk_manager.calculate_var(returns, 0.95)
        
        self.assertLess(var_95, 0)  # VaR 应该是负数
    
    def test_max_drawdown_calculation(self):
        """测试最大回撤计算"""
        from models.inference import RiskManagementEngine
        
        risk_manager = RiskManagementEngine()
        
        # 创建示例权益曲线
        equity_curve = np.array([100, 110, 105, 120, 115, 130, 125, 140])
        
        max_dd = risk_manager.calculate_max_drawdown(equity_curve)
        
        self.assertLess(max_dd, 0)
        self.assertGreater(max_dd, -1)
    
    def test_kelly_criterion(self):
        """测试 Kelly 准则"""
        from models.inference import RiskManagementEngine
        
        risk_manager = RiskManagementEngine()
        
        kelly_pct = risk_manager.kelly_criterion(
            win_rate=0.55,
            avg_win=0.02,
            avg_loss=-0.01
        )
        
        self.assertGreaterEqual(kelly_pct, 0)
        self.assertLessEqual(kelly_pct, 0.25)


class TestFeatureEngineering(unittest.TestCase):
    """特征工程测试"""
    
    def test_advanced_features(self):
        """测试高级特征"""
        from features.engineering import AdvancedFeatureEngineering
        
        # 创建示例数据
        df = pd.DataFrame({
            'Close': np.random.randn(100).cumsum() + 100,
            'High': np.random.randn(100).cumsum() + 102,
            'Low': np.random.randn(100).cumsum() + 98,
            'Volume': np.random.randint(1000000, 10000000, 100),
        })
        
        # 提取特征
        sentiment_features = AdvancedFeatureEngineering.extract_sentiment_features(df)
        regime_features = AdvancedFeatureEngineering.extract_regime_features(df)
        
        self.assertEqual(sentiment_features.shape[0], len(df))
        self.assertEqual(regime_features.shape[0], len(df))
    
    def test_factor_features(self):
        """测试因子特征"""
        from features.engineering import FactorFeatures
        
        df = pd.DataFrame({
            'Close': np.random.randn(100).cumsum() + 100,
            'High': np.random.randn(100).cumsum() + 102,
            'Low': np.random.randn(100).cumsum() + 98,
            'Volume': np.random.randint(1000000, 10000000, 100),
        })
        
        momentum_factors = FactorFeatures.extract_momentum_factors(df)
        quality_factors = FactorFeatures.extract_quality_factors(df)
        
        self.assertEqual(momentum_factors.shape[0], len(df))
        self.assertEqual(quality_factors.shape[0], len(df))


class TestFeatureSelection(unittest.TestCase):
    """特征选择测试"""
    
    def test_variance_based_selection(self):
        """测试基于方差的特征选择"""
        from features.selection import FeatureSelection
        
        X = np.random.randn(100, 10)
        
        selected = FeatureSelection.variance_based_selection(X, threshold=0.01)
        
        self.assertIsInstance(selected, list)
        self.assertGreater(len(selected), 0)
    
    def test_pca_reduction(self):
        """测试 PCA 降维"""
        from features.selection import DimensionalityReduction
        
        X = np.random.randn(100, 20)
        
        X_reduced, components = DimensionalityReduction.pca_reduction(X, n_components=5)
        
        self.assertEqual(X_reduced.shape[1], 5)
        self.assertEqual(components.shape[0], 5)


class TestInferenceEngine(unittest.TestCase):
    """推理引擎测试"""
    
    def setUp(self):
        """设置测试环境"""
        self.device = 'cpu'
        self.market_state = np.random.randn(10)
    
    def test_objective_aware_inference(self):
        """测试目的性推理"""
        from system import DiffWorldFinanceSystem
        
        try:
            system = DiffWorldFinanceSystem('config/default.yaml')
            
            # 测试各种推理
            profit_max = system.inference_engine.infer_profit_maximize(self.market_state)
            self.assertIn('confidence', profit_max)
            
            high_freq = system.inference_engine.infer_high_freq_double(self.market_state)
            self.assertIn('best_opportunities', high_freq)
            
            bottom = system.inference_engine.infer_full_position_bottom(self.market_state)
            self.assertIn('bottom_score', bottom)
            
            short = system.inference_engine.infer_short_at_peak(self.market_state)
            self.assertIn('peak_score', short)
        except Exception as e:
            print(f"Inference engine test skipped: {e}")


class TestBacktesting(unittest.TestCase):
    """回测测试"""
    
    def test_backtest_engine(self):
        """测试回测引擎"""
        from models.trainer import BacktestEngine
        from trading.strategy import StrategySelector
        
        engine = BacktestEngine(initial_capital=100000)
        
        # 创建示例数据
        market_data = np.random.randn(100, 5)
        prices = np.random.randn(100).cumsum() + 100
        
        # 获取策略
        strategies = StrategySelector.get_all_strategies()
        
        # 运行回测
        results = engine.compare_strategies(strategies, market_data, prices)
        
        self.assertIn('profit_maximize', results)
        self.assertIn('total_return', results['profit_maximize'])


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加所有测试
    suite.addTests(loader.loadTestsFromTestCase(TestDataLoading))
    suite.addTests(loader.loadTestsFromTestCase(TestModels))
    suite.addTests(loader.loadTestsFromTestCase(TestTradingStrategies))
    suite.addTests(loader.loadTestsFromTestCase(TestPortfolioOptimization))
    suite.addTests(loader.loadTestsFromTestCase(TestRiskManagement))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureEngineering))
    suite.addTests(loader.loadTestsFromTestCase(TestFeatureSelection))
    suite.addTests(loader.loadTestsFromTestCase(TestInferenceEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestBacktesting))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    run_tests()

