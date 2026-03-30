import numpy as np
import torch
from typing import Dict, List, Tuple
from enum import Enum


class TradeSignal(Enum):
    """交易信号"""
    BUY = 1
    SELL = -1
    HOLD = 0


class TradingStrategy:
    """交易策略基类"""
    
    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.position = 0.0
        self.entry_price = 0.0
        self.trades = []
    
    def calculate_signal(self, market_state: np.ndarray) -> TradeSignal:
        raise NotImplementedError
    
    def execute_trade(self, signal: TradeSignal, price: float, volume: float):
        raise NotImplementedError


class ProfitMaximizeStrategy(TradingStrategy):
    """盈利最大化策略"""
    
    def __init__(self, initial_capital: float = 100000.0, profit_threshold: float = 0.02):
        super().__init__(initial_capital)
        self.profit_threshold = profit_threshold
    
    def calculate_signal(self, market_state: np.ndarray) -> TradeSignal:
        """
        market_state: [price, rsi, macd, volume_ratio, ...]
        """
        price = market_state[0]
        rsi = market_state[1]
        
        # 简单策略：RSI < 30 买入，RSI > 70 卖出
        if rsi < 30 and self.position == 0:
            return TradeSignal.BUY
        elif rsi > 70 and self.position > 0:
            return TradeSignal.SELL
        
        return TradeSignal.HOLD
    
    def execute_trade(self, signal: TradeSignal, price: float, volume: float = 1.0):
        if signal == TradeSignal.BUY and self.position == 0:
            position_size = (self.current_capital * 0.95) / price
            self.position = position_size
            self.entry_price = price
            self.current_capital *= 0.05
            self.trades.append(('BUY', price, position_size))
        
        elif signal == TradeSignal.SELL and self.position > 0:
            exit_value = self.position * price
            profit = exit_value - (self.position * self.entry_price)
            self.current_capital += exit_value
            self.trades.append(('SELL', price, self.position, profit))
            self.position = 0.0


class HighFrequencyDoubleStrategy(TradingStrategy):
    """高频翻倍策略"""
    
    def __init__(self, initial_capital: float = 100000.0, target_return: float = 1.0):
        super().__init__(initial_capital)
        self.target_return = target_return
        self.leverage = 2.0
    
    def calculate_signal(self, market_state: np.ndarray) -> TradeSignal:
        """高频交易信号"""
        price = market_state[0]
        momentum = market_state[1]
        volume_ratio = market_state[2]
        
        # 高频条件：强动量 + 高成交量
        if momentum > 0.01 and volume_ratio > 1.5 and self.position == 0:
            return TradeSignal.BUY
        elif momentum < -0.01 and self.position > 0:
            return TradeSignal.SELL
        
        return TradeSignal.HOLD
    
    def execute_trade(self, signal: TradeSignal, price: float, volume: float = 1.0):
        if signal == TradeSignal.BUY and self.position == 0:
            # 使用杠杆
            position_size = (self.current_capital * self.leverage) / price
            self.position = position_size
            self.entry_price = price
            self.trades.append(('BUY_LEVERAGE', price, position_size, self.leverage))
        
        elif signal == TradeSignal.SELL and self.position > 0:
            exit_value = self.position * price
            profit = exit_value - (self.position * self.entry_price)
            self.current_capital += exit_value
            self.trades.append(('SELL_LEVERAGE', price, self.position, profit))
            self.position = 0.0


class FullPositionBottomStrategy(TradingStrategy):
    """满融满仓抄底策略"""
    
    def __init__(self, initial_capital: float = 100000.0, bottom_threshold: float = -0.05):
        super().__init__(initial_capital)
        self.bottom_threshold = bottom_threshold
        self.max_leverage = 3.0
    
    def calculate_signal(self, market_state: np.ndarray) -> TradeSignal:
        """抄底信号"""
        price_change = market_state[0]
        rsi = market_state[1]
        bb_position = market_state[2]
        
        # 抄底条件：大幅下跌 + RSI极低 + 价格在布林带下轨
        if price_change < self.bottom_threshold and rsi < 20 and bb_position < 0.2:
            return TradeSignal.BUY
        elif rsi > 50:
            return TradeSignal.SELL
        
        return TradeSignal.HOLD
    
    def execute_trade(self, signal: TradeSignal, price: float, volume: float = 1.0):
        if signal == TradeSignal.BUY and self.position == 0:
            # 满融满仓：最大杠杆
            position_size = (self.current_capital * self.max_leverage) / price
            self.position = position_size
            self.entry_price = price
            self.trades.append(('FULL_POSITION_BUY', price, position_size, self.max_leverage))
        
        elif signal == TradeSignal.SELL and self.position > 0:
            exit_value = self.position * price
            profit = exit_value - (self.position * self.entry_price)
            self.current_capital += exit_value
            self.trades.append(('FULL_POSITION_SELL', price, self.position, profit))
            self.position = 0.0


class ShortAtPeakStrategy(TradingStrategy):
    """高点做空策略"""
    
    def __init__(self, initial_capital: float = 100000.0, peak_threshold: float = 0.05):
        super().__init__(initial_capital)
        self.peak_threshold = peak_threshold
        self.short_position = 0.0
    
    def calculate_signal(self, market_state: np.ndarray) -> TradeSignal:
        """做空信号"""
        price_change = market_state[0]
        rsi = market_state[1]
        bb_position = market_state[2]
        
        # 做空条件：大幅上涨 + RSI极高 + 价格在布林带上轨
        if price_change > self.peak_threshold and rsi > 80 and bb_position > 0.8:
            return TradeSignal.SELL
        elif rsi < 50:
            return TradeSignal.BUY
        
        return TradeSignal.HOLD
    
    def execute_trade(self, signal: TradeSignal, price: float, volume: float = 1.0):
        if signal == TradeSignal.SELL and self.short_position == 0:
            # 开空头
            position_size = (self.current_capital * 0.9) / price
            self.short_position = position_size
            self.entry_price = price
            self.trades.append(('SHORT_OPEN', price, position_size))
        
        elif signal == TradeSignal.BUY and self.short_position > 0:
            # 平空头
            exit_value = self.short_position * price
            profit = (self.short_position * self.entry_price) - exit_value
            self.current_capital += profit
            self.trades.append(('SHORT_CLOSE', price, self.short_position, profit))
            self.short_position = 0.0


class StrategySelector:
    """策略选择器"""
    
    STRATEGIES = {
        'profit_maximize': ProfitMaximizeStrategy,
        'high_freq_double': HighFrequencyDoubleStrategy,
        'full_position_bottom': FullPositionBottomStrategy,
        'short_at_peak': ShortAtPeakStrategy,
    }
    
    @classmethod
    def get_strategy(cls, strategy_name: str, **kwargs) -> TradingStrategy:
        if strategy_name not in cls.STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy_name}")
        return cls.STRATEGIES[strategy_name](**kwargs)
    
    @classmethod
    def get_all_strategies(cls, **kwargs) -> Dict[str, TradingStrategy]:
        return {name: strategy_class(**kwargs) 
                for name, strategy_class in cls.STRATEGIES.items()}

