import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from enum import Enum


class FinancialAssetType(Enum):
    """金融资产类型"""
    STOCK = "stock"                    # 股票
    BOND = "bond"                      # 债券
    OPTION = "option"                  # 期权
    FUTURES = "futures"                # 期货
    FUND = "fund"                      # 基金（公募/私募）
    TRUST = "trust"                    # 信托
    INSURANCE = "insurance"            # 保险
    VENTURE_CAPITAL = "venture_capital" # 创业投资
    PRIVATE_EQUITY = "private_equity"  # 私募股权


class MultimodalFinancialFeatureExtractor:
    """多模态金融特征提取器"""
    
    @staticmethod
    def extract_stock_features(df: pd.DataFrame) -> np.ndarray:
        """提取股票特征"""
        features = []
        
        # 价格特征
        returns = df['Close'].pct_change().values
        features.append(returns)
        
        # 成交量特征
        volume_norm = (df['Volume'] - df['Volume'].mean()) / (df['Volume'].std() + 1e-8)
        features.append(volume_norm.values)
        
        # 波动率
        volatility = df['Close'].pct_change().rolling(20).std().values
        features.append(volatility)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_bond_features(bond_data: pd.DataFrame) -> np.ndarray:
        """提取债券特征"""
        features = []
        
        # 收益率变化
        yield_change = bond_data['Yield'].pct_change().values
        features.append(yield_change)
        
        # 期限溢价
        if 'Duration' in bond_data.columns:
            duration = bond_data['Duration'].values
            features.append(duration)
        
        # 信用利差
        if 'Spread' in bond_data.columns:
            spread = bond_data['Spread'].values
            features.append(spread)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_option_features(option_data: pd.DataFrame) -> np.ndarray:
        """提取期权特征"""
        features = []
        
        # 隐含波动率
        if 'IV' in option_data.columns:
            iv = option_data['IV'].values
            features.append(iv)
        
        # Delta
        if 'Delta' in option_data.columns:
            delta = option_data['Delta'].values
            features.append(delta)
        
        # Gamma
        if 'Gamma' in option_data.columns:
            gamma = option_data['Gamma'].values
            features.append(gamma)
        
        # Theta
        if 'Theta' in option_data.columns:
            theta = option_data['Theta'].values
            features.append(theta)
        
        # Vega
        if 'Vega' in option_data.columns:
            vega = option_data['Vega'].values
            features.append(vega)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_fund_features(fund_data: pd.DataFrame) -> np.ndarray:
        """提取基金特征"""
        features = []
        
        # 基金净值变化
        nav_change = fund_data['NAV'].pct_change().values
        features.append(nav_change)
        
        # 基金规模
        if 'Size' in fund_data.columns:
            size_norm = (fund_data['Size'] - fund_data['Size'].mean()) / (fund_data['Size'].std() + 1e-8)
            features.append(size_norm.values)
        
        # 基金费率
        if 'Fee' in fund_data.columns:
            fee = fund_data['Fee'].values
            features.append(fee)
        
        # 基金收益率
        if 'Return' in fund_data.columns:
            returns = fund_data['Return'].values
            features.append(returns)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_trust_features(trust_data: pd.DataFrame) -> np.ndarray:
        """提取信托特征"""
        features = []
        
        # 信托收益率
        if 'Yield' in trust_data.columns:
            yield_rate = trust_data['Yield'].values
            features.append(yield_rate)
        
        # 信托规模
        if 'Size' in trust_data.columns:
            size_norm = (trust_data['Size'] - trust_data['Size'].mean()) / (trust_data['Size'].std() + 1e-8)
            features.append(size_norm.values)
        
        # 信托期限
        if 'Duration' in trust_data.columns:
            duration = trust_data['Duration'].values
            features.append(duration)
        
        # 风险等级
        if 'RiskLevel' in trust_data.columns:
            risk = trust_data['RiskLevel'].values
            features.append(risk)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_insurance_features(insurance_data: pd.DataFrame) -> np.ndarray:
        """提取保险特征"""
        features = []
        
        # 保险费率
        if 'Premium' in insurance_data.columns:
            premium = insurance_data['Premium'].values
            features.append(premium)
        
        # 赔付率
        if 'ClaimRatio' in insurance_data.columns:
            claim_ratio = insurance_data['ClaimRatio'].values
            features.append(claim_ratio)
        
        # 保险资产
        if 'Assets' in insurance_data.columns:
            assets_norm = (insurance_data['Assets'] - insurance_data['Assets'].mean()) / (insurance_data['Assets'].std() + 1e-8)
            features.append(assets_norm.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_venture_capital_features(vc_data: pd.DataFrame) -> np.ndarray:
        """提取创业投资特征"""
        features = []
        
        # 投资回报率
        if 'ROI' in vc_data.columns:
            roi = vc_data['ROI'].values
            features.append(roi)
        
        # 投资阶段
        if 'Stage' in vc_data.columns:
            stage = vc_data['Stage'].values
            features.append(stage)
        
        # 投资组合多样性
        if 'Diversity' in vc_data.columns:
            diversity = vc_data['Diversity'].values
            features.append(diversity)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_private_equity_features(pe_data: pd.DataFrame) -> np.ndarray:
        """提取私募股权特征"""
        features = []
        
        # 基金回报
        if 'Return' in pe_data.columns:
            returns = pe_data['Return'].values
            features.append(returns)
        
        # 杠杆比率
        if 'Leverage' in pe_data.columns:
            leverage = pe_data['Leverage'].values
            features.append(leverage)
        
        # 投资期限
        if 'Duration' in pe_data.columns:
            duration = pe_data['Duration'].values
            features.append(duration)
        
        return np.stack(features, axis=1)


class MultimodalTradingFeatureExtractor:
    """多模态交易特征提取器"""
    
    @staticmethod
    def extract_equity_trading_features(df: pd.DataFrame) -> np.ndarray:
        """提取股票交易特征"""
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
        
        # 买卖压力
        if 'Bid' in df.columns and 'Ask' in df.columns:
            bid_ask_spread = (df['Ask'] - df['Bid']) / df['Close']
            features.append(bid_ask_spread.values)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_option_trading_features(option_data: pd.DataFrame) -> np.ndarray:
        """提取期权交易特征"""
        features = []
        
        # 期权价格变化
        if 'Price' in option_data.columns:
            price_change = option_data['Price'].pct_change().values
            features.append(price_change)
        
        # 成交量
        if 'Volume' in option_data.columns:
            volume = option_data['Volume'].values
            features.append(volume)
        
        # 持仓量
        if 'OpenInterest' in option_data.columns:
            oi = option_data['OpenInterest'].values
            features.append(oi)
        
        # 期权流
        if 'Flow' in option_data.columns:
            flow = option_data['Flow'].values
            features.append(flow)
        
        return np.stack(features, axis=1)
    
    @staticmethod
    def extract_futures_trading_features(futures_data: pd.DataFrame) -> np.ndarray:
        """提取期货交易特征"""
        features = []
        
        # 期货价格变化
        if 'Price' in futures_data.columns:
            price_change = futures_data['Price'].pct_change().values
            features.append(price_change)
        
        # 持仓量
        if 'OpenInterest' in futures_data.columns:
            oi = futures_data['OpenInterest'].values
            features.append(oi)
        
        # 基差
        if 'Basis' in futures_data.columns:
            basis = futures_data['Basis'].values
            features.append(basis)
        
        return np.stack(features, axis=1)


class CrossModalityFusionLayer:
    """跨模态融合层"""
    
    @staticmethod
    def fuse_financial_modalities(modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """融合金融模态"""
        features_list = []
        
        for asset_type, features in modalities.items():
            if features is not None and len(features) > 0:
                features_list.append(features)
        
        if features_list:
            return np.concatenate(features_list, axis=1)
        else:
            return np.array([])
    
    @staticmethod
    def fuse_trading_modalities(modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """融合交易模态"""
        features_list = []
        
        for trade_type, features in modalities.items():
            if features is not None and len(features) > 0:
                features_list.append(features)
        
        if features_list:
            return np.concatenate(features_list, axis=1)
        else:
            return np.array([])
    
    @staticmethod
    def fuse_all_modalities(financial_modalities: Dict[str, np.ndarray],
                           trading_modalities: Dict[str, np.ndarray]) -> np.ndarray:
        """融合所有模态"""
        financial_fused = CrossModalityFusionLayer.fuse_financial_modalities(financial_modalities)
        trading_fused = CrossModalityFusionLayer.fuse_trading_modalities(trading_modalities)
        
        if len(financial_fused) > 0 and len(trading_fused) > 0:
            return np.concatenate([financial_fused, trading_fused], axis=1)
        elif len(financial_fused) > 0:
            return financial_fused
        else:
            return trading_fused

