"""
DiffWorldFinance 实时交易执行引擎
"""

import asyncio
import logging
from typing import Dict, List, Optional, Callable
from datetime import datetime
import numpy as np

from trading.brokers import BrokerAPI, Order, BrokerFactory

logger = logging.getLogger(__name__)


class RealTimeExecutor:
    """实时交易执行器"""
    
    def __init__(self, broker: BrokerAPI, system):
        self.broker = broker
        self.system = system
        self.running = False
        self.orders = {}
        self.positions = {}
        self.callbacks = []
    
    async def start(self):
        """启动执行器"""
        try:
            await self.broker.connect()
            self.running = True
            logger.info("Real-time executor started")
        except Exception as e:
            logger.error(f"Failed to start executor: {e}")
            raise
    
    async def stop(self):
        """停止执行器"""
        try:
            self.running = False
            await self.broker.disconnect()
            logger.info("Real-time executor stopped")
        except Exception as e:
            logger.error(f"Failed to stop executor: {e}")
    
    async def execute_signal(self, signal: Dict, market_data: np.ndarray, 
                            prices: np.ndarray) -> Optional[str]:
        """执行交易信号"""
        if not self.running:
            logger.warning("Executor not running")
            return None
        
        try:
            strategy = signal['selected_strategy']['strategy']
            confidence = signal['selected_strategy'].get('confidence', 0)
            
            # 根据策略和信心度计算头寸大小
            position_size = self._calculate_position_size(confidence)
            
            # 获取当前账户信息
            account = await self.broker.get_account()
            
            # 生成订单
            orders = self._generate_orders(strategy, position_size, prices[-1], account)
            
            # 执行订单
            order_ids = []
            for order in orders:
                try:
                    order_id = await self.broker.place_order(order)
                    order_ids.append(order_id)
                    self.orders[order_id] = order
                    
                    # 触发回调
                    await self._trigger_callbacks('order_placed', {
                        'order_id': order_id,
                        'order': order,
                        'timestamp': datetime.now()
                    })
                except Exception as e:
                    logger.error(f"Failed to place order: {e}")
            
            return order_ids[0] if order_ids else None
        
        except Exception as e:
            logger.error(f"Failed to execute signal: {e}")
            return None
    
    def _calculate_position_size(self, confidence: float) -> float:
        """计算头寸大小"""
        # 基于信心度的头寸规模
        base_size = 0.1  # 基础头寸 10%
        max_size = 0.5   # 最大头寸 50%
        
        position_size = base_size + (confidence * (max_size - base_size))
        return np.clip(position_size, 0, max_size)
    
    def _generate_orders(self, strategy: str, position_size: float, 
                        current_price: float, account) -> List[Order]:
        """生成订单"""
        orders = []
        
        # 计算订单数量
        available_capital = account.available_balance
        order_quantity = (available_capital * position_size) / current_price
        
        if strategy == 'profit_maximize':
            # 买入订单
            order = Order(
                symbol='AAPL',  # 示例
                side='BUY',
                quantity=order_quantity,
                price=current_price,
                order_type='MARKET',
                timestamp=datetime.now()
            )
            orders.append(order)
        
        elif strategy == 'high_freq_double':
            # 高频交易：多个小订单
            num_orders = 3
            qty_per_order = order_quantity / num_orders
            
            for i in range(num_orders):
                order = Order(
                    symbol='AAPL',
                    side='BUY',
                    quantity=qty_per_order,
                    price=current_price * (1 - 0.001 * i),
                    order_type='LIMIT',
                    timestamp=datetime.now()
                )
                orders.append(order)
        
        elif strategy == 'full_position_bottom':
            # 满仓抄底
            order = Order(
                symbol='AAPL',
                side='BUY',
                quantity=order_quantity * 2,  # 使用杠杆
                price=current_price,
                order_type='MARKET',
                timestamp=datetime.now()
            )
            orders.append(order)
        
        elif strategy == 'short_at_peak':
            # 高点做空
            order = Order(
                symbol='AAPL',
                side='SELL',
                quantity=order_quantity,
                price=current_price,
                order_type='MARKET',
                timestamp=datetime.now()
            )
            orders.append(order)
        
        return orders
    
    async def monitor_positions(self):
        """监控头寸"""
        while self.running:
            try:
                positions = await self.broker.get_positions()
                
                for position in positions:
                    self.positions[position.symbol] = position
                    
                    # 检查止损
                    if position.pnl_pct < -0.05:  # 5% 止损
                        logger.warning(f"Stop loss triggered for {position.symbol}")
                        await self._trigger_callbacks('stop_loss', {
                            'position': position,
                            'timestamp': datetime.now()
                        })
                
                await asyncio.sleep(60)  # 每分钟检查一次
            
            except Exception as e:
                logger.error(f"Error monitoring positions: {e}")
                await asyncio.sleep(60)
    
    async def _trigger_callbacks(self, event: str, data: Dict):
        """触发回调"""
        for callback in self.callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event, data)
                else:
                    callback(event, data)
            except Exception as e:
                logger.error(f"Error in callback: {e}")
    
    def register_callback(self, callback: Callable):
        """注册回调"""
        self.callbacks.append(callback)


class MultiStrategyExecutor:
    """多策略执行器"""
    
    def __init__(self, broker: BrokerAPI, system):
        self.broker = broker
        self.system = system
        self.executors = {}
        self.strategy_weights = {}
    
    async def start(self):
        """启动多策略执行器"""
        try:
            await self.broker.connect()
            logger.info("Multi-strategy executor started")
        except Exception as e:
            logger.error(f"Failed to start multi-strategy executor: {e}")
            raise
    
    async def stop(self):
        """停止多策略执行器"""
        try:
            await self.broker.disconnect()
            logger.info("Multi-strategy executor stopped")
        except Exception as e:
            logger.error(f"Failed to stop multi-strategy executor: {e}")
    
    def add_strategy(self, strategy_name: str, weight: float = 0.25):
        """添加策略"""
        self.strategy_weights[strategy_name] = weight
        logger.info(f"Added strategy: {strategy_name} with weight {weight}")
    
    async def execute_ensemble(self, market_data: np.ndarray, 
                              prices: np.ndarray) -> Dict:
        """执行集合策略"""
        try:
            # 获取所有策略的信号
            signals = {}
            for strategy_name in self.strategy_weights.keys():
                signal = await self._get_strategy_signal(strategy_name, market_data)
                signals[strategy_name] = signal
            
            # 融合信号
            ensemble_signal = self._ensemble_signals(signals)
            
            # 执行融合后的信号
            executor = RealTimeExecutor(self.broker, self.system)
            await executor.start()
            order_id = await executor.execute_signal(ensemble_signal, market_data, prices)
            await executor.stop()
            
            return {
                'ensemble_signal': ensemble_signal,
                'individual_signals': signals,
                'order_id': order_id,
                'timestamp': datetime.now()
            }
        
        except Exception as e:
            logger.error(f"Error executing ensemble: {e}")
            return None
    
    async def _get_strategy_signal(self, strategy_name: str, 
                                  market_data: np.ndarray) -> Dict:
        """获取策略信号"""
        # 这里应该调用系统的推理引擎
        # 示例实现
        return {
            'strategy': strategy_name,
            'confidence': np.random.random(),
            'timestamp': datetime.now()
        }
    
    def _ensemble_signals(self, signals: Dict) -> Dict:
        """融合信号"""
        # 加权平均信心度
        total_weight = sum(self.strategy_weights.values())
        weighted_confidence = sum(
            signals[strategy].get('confidence', 0) * self.strategy_weights[strategy]
            for strategy in signals.keys()
        ) / total_weight
        
        # 选择信心度最高的策略
        best_strategy = max(signals.keys(), 
                           key=lambda s: signals[s].get('confidence', 0))
        
        return {
            'selected_strategy': {
                'strategy': best_strategy,
                'confidence': weighted_confidence,
                'reason': 'Ensemble of multiple strategies'
            },
            'individual_signals': signals,
            'timestamp': datetime.now()
        }


class RiskAwareExecutor:
    """风险感知执行器"""
    
    def __init__(self, broker: BrokerAPI, system, max_drawdown: float = -0.20):
        self.broker = broker
        self.system = system
        self.max_drawdown = max_drawdown
        self.initial_capital = None
        self.peak_capital = None
    
    async def start(self):
        """启动风险感知执行器"""
        try:
            await self.broker.connect()
            account = await self.broker.get_account()
            self.initial_capital = account.total_value
            self.peak_capital = account.total_value
            logger.info("Risk-aware executor started")
        except Exception as e:
            logger.error(f"Failed to start risk-aware executor: {e}")
            raise
    
    async def execute_with_risk_control(self, signal: Dict, market_data: np.ndarray,
                                       prices: np.ndarray) -> Optional[str]:
        """执行带风险控制的交易"""
        try:
            # 检查风险限制
            account = await self.broker.get_account()
            current_capital = account.total_value
            
            # 更新峰值
            if current_capital > self.peak_capital:
                self.peak_capital = current_capital
            
            # 计算回撤
            drawdown = (current_capital - self.peak_capital) / self.peak_capital
            
            if drawdown < self.max_drawdown:
                logger.warning(f"Max drawdown limit reached: {drawdown:.2%}")
                return None
            
            # 根据回撤调整头寸大小
            position_size_multiplier = 1 + drawdown / self.max_drawdown
            
            # 执行交易
            executor = RealTimeExecutor(self.broker, self.system)
            await executor.start()
            
            # 调整信号的信心度
            adjusted_signal = signal.copy()
            adjusted_signal['selected_strategy']['confidence'] *= position_size_multiplier
            
            order_id = await executor.execute_signal(adjusted_signal, market_data, prices)
            await executor.stop()
            
            return order_id
        
        except Exception as e:
            logger.error(f"Error executing with risk control: {e}")
            return None

