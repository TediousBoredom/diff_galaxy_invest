import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import yfinance as yf
import ta


class FinancialDataLoader:
    """金融数据加载器"""
    
    def __init__(self, symbols: List[str], start_date: str, end_date: str):
        self.symbols = symbols
        self.start_date = start_date
        self.end_date = end_date
        self.data = {}
    
    def load_market_data(self) -> Dict[str, pd.DataFrame]:
        """加载市场数据"""
        for symbol in self.symbols:
            df = yf.download(symbol, start=self.start_date, end=self.end_date, progress=False)
            self.data[symbol] = df
        return self.data
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加技术指标"""
        # RSI
        df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
        # MACD
        macd = ta.trend.macd(df['Close'])
        df['macd'] = macd
        # Bollinger Bands
        bb = ta.volatility.bollinger_bands(df['Close'], window=20)
        df['bb_high'] = bb.iloc[:, 0]
        df['bb_mid'] = bb.iloc[:, 1]
        df['bb_low'] = bb.iloc[:, 2]
        # Volume MA
        df['volume_ma'] = df['Volume'].rolling(window=20).mean()
        
        return df.dropna()


class MultimodalFeatureExtractor:
    """多模态特征提取器"""
    
    @staticmethod
    def extract_financial_features(df: pd.DataFrame) -> np.ndarray:
        """提取金融特征"""
        features = []
        
        # 价格特征
        returns = df['Close'].pct_change().values
        features.append(returns)
        
        # 成交量特征
        volume_norm = (df['Volume'] - df['Volume'].mean()) / df['Volume'].std()
        features.append(volume_norm.values)
        
        # 技术指标特征
        features.append(df['rsi'].values / 100.0)  # 归一化到 [0, 1]
        features.append(df['macd'].values)
        
        # Bollinger Bands 特征
        bb_position = (df['Close'] - df['bb_low']) / (df['bb_high'] - df['bb_low'])
        features.append(bb_position.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_trading_features(df: pd.DataFrame) -> np.ndarray:
        """提取交易特征"""
        features = []
        
        # 价格动量
        momentum = df['Close'].diff().values
        features.append(momentum)
        
        # 成交量变化
        volume_change = df['Volume'].pct_change().values
        features.append(volume_change)
        
        # 高低价差
        hl_ratio = (df['High'] - df['Low']) / df['Close']
        features.append(hl_ratio.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def combine_modalities(financial_features: np.ndarray, 
                          trading_features: np.ndarray) -> np.ndarray:
        """融合多模态特征"""
        return np.concatenate([financial_features, trading_features], axis=1)

