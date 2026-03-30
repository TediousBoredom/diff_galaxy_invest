import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from scipy import stats


class AdvancedFeatureEngineering:
    """高级特征工程"""
    
    @staticmethod
    def extract_market_microstructure(df: pd.DataFrame) -> np.ndarray:
        """提取市场微观结构特征"""
        features = []
        
        # 买卖价差
        if 'Bid' in df.columns and 'Ask' in df.columns:
            spread = (df['Ask'] - df['Bid']) / df['Close']
            features.append(spread.values)
        
        # 订单不平衡
        if 'BidVolume' in df.columns and 'AskVolume' in df.columns:
            imbalance = (df['BidVolume'] - df['AskVolume']) / (df['BidVolume'] + df['AskVolume'])
            features.append(imbalance.values)
        
        # 成交量加权平均价格 (VWAP)
        if 'Volume' in df.columns:
            vwap = (df['Close'] * df['Volume']).rolling(20).sum() / df['Volume'].rolling(20).sum()
            features.append(vwap.values)
        
        return np.stack(features, axis=1) if features else np.array([])
    
    @staticmethod
    def extract_sentiment_features(df: pd.DataFrame) -> np.ndarray:
        """提取情绪特征"""
        features = []
        
        # 价格动量情绪
        returns = df['Close'].pct_change()
        momentum_sentiment = returns.rolling(20).mean() / (returns.rolling(20).std() + 1e-8)
        features.append(momentum_sentiment.values)
        
        # 成交量情绪
        volume_ma = df['Volume'].rolling(20).mean()
        volume_sentiment = (df['Volume'] - volume_ma) / volume_ma
        features.append(volume_sentiment.values)
        
        # 波动率情绪
        volatility = df['Close'].pct_change().rolling(20).std()
        vol_sentiment = (volatility - volatility.rolling(60).mean()) / (volatility.rolling(60).std() + 1e-8)
        features.append(vol_sentiment.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_regime_features(df: pd.DataFrame) -> np.ndarray:
        """提取制度特征"""
        features = []
        
        # 趋势强度
        returns = df['Close'].pct_change()
        trend_strength = returns.rolling(20).mean() / (returns.rolling(20).std() + 1e-8)
        features.append(trend_strength.values)
        
        # 波动率制度
        volatility = df['Close'].pct_change().rolling(20).std()
        vol_regime = (volatility > volatility.rolling(60).mean()).astype(float)
        features.append(vol_regime.values)
        
        # 成交量制度
        volume_ma = df['Volume'].rolling(20).mean()
        vol_regime = (df['Volume'] > volume_ma).astype(float)
        features.append(vol_regime.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_correlation_features(df: pd.DataFrame, lookback: int = 60) -> np.ndarray:
        """提取相关性特征"""
        features = []
        
        # 价格与成交量相关性
        returns = df['Close'].pct_change()
        volume_change = df['Volume'].pct_change()
        corr = returns.rolling(lookback).corr(volume_change)
        features.append(corr.values)
        
        # 价格与波动率相关性
        volatility = df['Close'].pct_change().rolling(20).std()
        corr = returns.rolling(lookback).corr(volatility)
        features.append(corr.values)
        
        return np.stack(features, axis=1)


class CrossAssetFeatures:
    """跨资产特征"""
    
    @staticmethod
    def extract_correlation_matrix(price_data: Dict[str, np.ndarray], 
                                   lookback: int = 60) -> np.ndarray:
        """提取相关性矩阵"""
        symbols = list(price_data.keys())
        n_assets = len(symbols)
        
        returns_dict = {}
        for symbol, prices in price_data.items():
            returns_dict[symbol] = np.diff(prices) / prices[:-1]
        
        # 计算滚动相关性
        correlations = []
        for i in range(lookback, len(list(returns_dict.values())[0])):
            corr_matrix = np.corrcoef([returns[i-lookback:i] for returns in returns_dict.values()])
            correlations.append(corr_matrix)
        
        return np.array(correlations)
    
    @staticmethod
    def extract_beta_features(asset_returns: np.ndarray, 
                             market_returns: np.ndarray,
                             lookback: int = 60) -> np.ndarray:
        """提取 Beta 特征"""
        betas = []
        
        for i in range(lookback, len(asset_returns)):
            asset_window = asset_returns[i-lookback:i]
            market_window = market_returns[i-lookback:i]
            
            covariance = np.cov(asset_window, market_window)[0, 1]
            market_variance = np.var(market_window)
            
            beta = covariance / (market_variance + 1e-8)
            betas.append(beta)
        
        return np.array(betas)
    
    @staticmethod
    def extract_alpha_features(asset_returns: np.ndarray,
                              market_returns: np.ndarray,
                              risk_free_rate: float = 0.02,
                              lookback: int = 60) -> np.ndarray:
        """提取 Alpha 特征"""
        alphas = []
        
        for i in range(lookback, len(asset_returns)):
            asset_window = asset_returns[i-lookback:i]
            market_window = market_returns[i-lookback:i]
            
            asset_return = np.mean(asset_window)
            market_return = np.mean(market_window)
            
            covariance = np.cov(asset_window, market_window)[0, 1]
            market_variance = np.var(market_window)
            beta = covariance / (market_variance + 1e-8)
            
            alpha = asset_return - (risk_free_rate + beta * (market_return - risk_free_rate))
            alphas.append(alpha)
        
        return np.array(alphas)


class FactorFeatures:
    """因子特征"""
    
    @staticmethod
    def extract_value_factors(df: pd.DataFrame) -> np.ndarray:
        """提取价值因子"""
        features = []
        
        # 价格与成交量比
        if 'Volume' in df.columns:
            pv_ratio = df['Close'] / (df['Volume'] + 1e-8)
            features.append(pv_ratio.values)
        
        # 价格与高低价比
        hl_ratio = df['Close'] / (df['High'] + 1e-8)
        features.append(hl_ratio.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_momentum_factors(df: pd.DataFrame) -> np.ndarray:
        """提取动量因子"""
        features = []
        
        # 短期动量
        returns_5 = df['Close'].pct_change(5)
        features.append(returns_5.values)
        
        # 中期动量
        returns_20 = df['Close'].pct_change(20)
        features.append(returns_20.values)
        
        # 长期动量
        returns_60 = df['Close'].pct_change(60)
        features.append(returns_60.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_quality_factors(df: pd.DataFrame) -> np.ndarray:
        """提取质量因子"""
        features = []
        
        # 波动率
        volatility = df['Close'].pct_change().rolling(20).std()
        features.append(volatility.values)
        
        # 夏普比率
        returns = df['Close'].pct_change()
        sharpe = returns.rolling(20).mean() / (returns.rolling(20).std() + 1e-8)
        features.append(sharpe.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_growth_factors(df: pd.DataFrame) -> np.ndarray:
        """提取增长因子"""
        features = []
        
        # 收益增长率
        returns = df['Close'].pct_change()
        growth = returns.rolling(20).mean()
        features.append(growth.values)
        
        # 成交量增长
        if 'Volume' in df.columns:
            volume_growth = df['Volume'].pct_change().rolling(20).mean()
            features.append(volume_growth.values)
        
        return np.stack(features, axis=1)


class NonlinearFeatures:
    """非线性特征"""
    
    @staticmethod
    def extract_polynomial_features(x: np.ndarray, degree: int = 2) -> np.ndarray:
        """提取多项式特征"""
        features = [x]
        
        for d in range(2, degree + 1):
            features.append(np.power(x, d))
        
        return np.concatenate(features, axis=1)
    
    @staticmethod
    def extract_interaction_features(x: np.ndarray) -> np.ndarray:
        """提取交互特征"""
        n_features = x.shape[1]
        interactions = []
        
        for i in range(n_features):
            for j in range(i + 1, n_features):
                interaction = x[:, i] * x[:, j]
                interactions.append(interaction)
        
        return np.stack(interactions, axis=1)
    
    @staticmethod
    def extract_rbf_features(x: np.ndarray, gamma: float = 0.1) -> np.ndarray:
        """提取 RBF 特征"""
        from sklearn.preprocessing import StandardScaler
        
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        
        # 计算 RBF 特征
        rbf_features = np.exp(-gamma * np.sum(x_scaled ** 2, axis=1, keepdims=True))
        
        return rbf_features

