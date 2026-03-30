import numpy as np
from typing import Dict, Tuple
from enum import Enum


class OptionType(Enum):
    """期权类型"""
    CALL = "call"
    PUT = "put"


class OptionGreeks:
    """期权希腊字母计算"""
    
    @staticmethod
    def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Black-Scholes 看涨期权定价"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        return call_price
    
    @staticmethod
    def black_scholes_put(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """Black-Scholes 看跌期权定价"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        return put_price
    
    @staticmethod
    def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """计算 Delta"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        
        if option_type == "call":
            return norm.cdf(d1)
        else:
            return norm.cdf(d1) - 1
    
    @staticmethod
    def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算 Gamma"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return norm.pdf(d1) / (S * sigma * np.sqrt(T))
    
    @staticmethod
    def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
        """计算 Vega"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return S * norm.pdf(d1) * np.sqrt(T) / 100
    
    @staticmethod
    def theta(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """计算 Theta"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == "call":
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) - 
                    r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
        else:
            theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) + 
                    r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
        
        return theta
    
    @staticmethod
    def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
        """计算 Rho"""
        from scipy.stats import norm
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == "call":
            return K * T * np.exp(-r * T) * norm.cdf(d2) / 100
        else:
            return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100


class OptionTradingStrategy:
    """期权交易策略"""
    
    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.positions = {}
    
    def covered_call_strategy(self, stock_price: float, strike: float, 
                             premium: float, shares: int) -> Dict:
        """备兑看涨期权策略"""
        return {
            'strategy': 'covered_call',
            'stock_position': shares,
            'call_sold': 1,
            'strike': strike,
            'premium_received': premium * shares,
            'max_profit': (strike - stock_price) * shares + premium * shares,
            'max_loss': stock_price * shares - premium * shares
        }
    
    def protective_put_strategy(self, stock_price: float, strike: float,
                               premium: float, shares: int) -> Dict:
        """保护性看跌期权策略"""
        return {
            'strategy': 'protective_put',
            'stock_position': shares,
            'put_bought': 1,
            'strike': strike,
            'premium_paid': premium * shares,
            'max_profit': float('inf'),
            'max_loss': (stock_price - strike) * shares + premium * shares
        }
    
    def bull_call_spread(self, stock_price: float, long_strike: float, 
                        short_strike: float, long_premium: float, 
                        short_premium: float) -> Dict:
        """牛市看涨价差策略"""
        return {
            'strategy': 'bull_call_spread',
            'long_call': long_strike,
            'short_call': short_strike,
            'net_debit': long_premium - short_premium,
            'max_profit': (short_strike - long_strike) - (long_premium - short_premium),
            'max_loss': long_premium - short_premium
        }
    
    def iron_condor(self, stock_price: float, put_strike: float, call_strike: float,
                   put_premium: float, call_premium: float) -> Dict:
        """铁鹰策略"""
        return {
            'strategy': 'iron_condor',
            'short_put': put_strike,
            'short_call': call_strike,
            'net_credit': put_premium + call_premium,
            'max_profit': put_premium + call_premium,
            'max_loss': (call_strike - put_strike) - (put_premium + call_premium)
        }


class FuturesTradingStrategy:
    """期货交易策略"""
    
    def __init__(self, initial_capital: float = 100000.0, contract_size: float = 100.0):
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.contract_size = contract_size
        self.positions = []
    
    def trend_following(self, price: float, ma_short: float, ma_long: float) -> str:
        """趋势跟踪策略"""
        if ma_short > ma_long:
            return "LONG"
        elif ma_short < ma_long:
            return "SHORT"
        else:
            return "HOLD"
    
    def mean_reversion(self, price: float, mean: float, std: float, 
                      threshold: float = 2.0) -> str:
        """均值回归策略"""
        z_score = (price - mean) / (std + 1e-8)
        
        if z_score < -threshold:
            return "LONG"
        elif z_score > threshold:
            return "SHORT"
        else:
            return "HOLD"
    
    def calendar_spread(self, near_price: float, far_price: float, 
                       spread_threshold: float = 0.5) -> Dict:
        """日历价差策略"""
        spread = far_price - near_price
        
        return {
            'strategy': 'calendar_spread',
            'near_contract': near_price,
            'far_contract': far_price,
            'spread': spread,
            'signal': 'BUY_SPREAD' if spread > spread_threshold else 'SELL_SPREAD'
        }
    
    def execute_position(self, signal: str, price: float, quantity: int = 1) -> Dict:
        """执行期货头寸"""
        position_value = price * self.contract_size * quantity
        
        if signal == "LONG":
            margin_required = position_value * 0.1  # 假设 10% 保证金
            if self.current_capital >= margin_required:
                self.current_capital -= margin_required
                self.positions.append({
                    'type': 'LONG',
                    'entry_price': price,
                    'quantity': quantity,
                    'margin': margin_required
                })
                return {'status': 'success', 'position': 'LONG'}
        
        elif signal == "SHORT":
            margin_required = position_value * 0.1
            if self.current_capital >= margin_required:
                self.current_capital -= margin_required
                self.positions.append({
                    'type': 'SHORT',
                    'entry_price': price,
                    'quantity': quantity,
                    'margin': margin_required
                })
                return {'status': 'success', 'position': 'SHORT'}
        
        return {'status': 'failed', 'reason': 'insufficient_margin'}
    
    def close_position(self, exit_price: float) -> Dict:
        """平仓"""
        if not self.positions:
            return {'status': 'failed', 'reason': 'no_position'}
        
        position = self.positions.pop()
        pnl = 0
        
        if position['type'] == 'LONG':
            pnl = (exit_price - position['entry_price']) * self.contract_size * position['quantity']
        else:
            pnl = (position['entry_price'] - exit_price) * self.contract_size * position['quantity']
        
        self.current_capital += position['margin'] + pnl
        
        return {
            'status': 'success',
            'pnl': pnl,
            'current_capital': self.current_capital
        }


class AdvancedDerivativesStrategy:
    """高级衍生品策略"""
    
    @staticmethod
    def volatility_arbitrage(implied_vol: float, realized_vol: float, 
                            threshold: float = 0.05) -> str:
        """波动率套利"""
        vol_diff = implied_vol - realized_vol
        
        if vol_diff > threshold:
            return "SELL_VOLATILITY"
        elif vol_diff < -threshold:
            return "BUY_VOLATILITY"
        else:
            return "HOLD"
    
    @staticmethod
    def skew_trading(atm_vol: float, otm_vol: float, itm_vol: float) -> str:
        """偏度交易"""
        skew = (otm_vol - atm_vol) - (atm_vol - itm_vol)
        
        if skew > 0:
            return "SELL_OTM_CALLS"
        else:
            return "BUY_OTM_CALLS"
    
    @staticmethod
    def term_structure_trading(short_term_vol: float, long_term_vol: float) -> str:
        """期限结构交易"""
        if short_term_vol > long_term_vol:
            return "SELL_SHORT_TERM"
        else:
            return "BUY_SHORT_TERM"

