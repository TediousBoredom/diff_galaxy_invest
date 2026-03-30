"""
DiffWorldFinance 实时交易集成模块
支持多个交易所和券商的统一接口
"""

import asyncio
import logging
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Order:
    """订单数据类"""
    symbol: str
    side: str  # 'BUY' or 'SELL'
    quantity: float
    price: float
    order_type: str  # 'MARKET' or 'LIMIT'
    timestamp: datetime
    order_id: Optional[str] = None
    status: str = 'PENDING'


@dataclass
class Position:
    """头寸数据类"""
    symbol: str
    quantity: float
    entry_price: float
    current_price: float
    pnl: float
    pnl_pct: float


@dataclass
class Account:
    """账户数据类"""
    balance: float
    available_balance: float
    total_value: float
    positions: List[Position]
    orders: List[Order]


class BrokerAPI(ABC):
    """券商 API 基类"""
    
    @abstractmethod
    async def connect(self):
        """连接到券商"""
        pass
    
    @abstractmethod
    async def disconnect(self):
        """断开连接"""
        pass
    
    @abstractmethod
    async def get_account(self) -> Account:
        """获取账户信息"""
        pass
    
    @abstractmethod
    async def get_positions(self) -> List[Position]:
        """获取头寸"""
        pass
    
    @abstractmethod
    async def place_order(self, order: Order) -> str:
        """下单"""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        pass
    
    @abstractmethod
    async def get_market_data(self, symbol: str) -> Dict:
        """获取市场数据"""
        pass


class AlpacaAPI(BrokerAPI):
    """Alpaca 美股券商 API"""
    
    def __init__(self, api_key: str, secret_key: str, base_url: str = None):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url or 'https://paper-trading-api.alpaca.markets'
        self.client = None
    
    async def connect(self):
        """连接到 Alpaca"""
        try:
            from alpaca_trade_api import REST
            self.client = REST(self.api_key, self.secret_key, self.base_url)
            logger.info("Connected to Alpaca")
        except Exception as e:
            logger.error(f"Failed to connect to Alpaca: {e}")
            raise
    
    async def disconnect(self):
        """断开连接"""
        self.client = None
        logger.info("Disconnected from Alpaca")
    
    async def get_account(self) -> Account:
        """获取账户信息"""
        try:
            account = self.client.get_account()
            positions = await self.get_positions()
            
            return Account(
                balance=float(account.cash),
                available_balance=float(account.cash),
                total_value=float(account.portfolio_value),
                positions=positions,
                orders=[]
            )
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            raise
    
    async def get_positions(self) -> List[Position]:
        """获取头寸"""
        try:
            positions_data = self.client.list_positions()
            positions = []
            
            for pos in positions_data:
                position = Position(
                    symbol=pos.symbol,
                    quantity=float(pos.qty),
                    entry_price=float(pos.avg_fill_price),
                    current_price=float(pos.current_price),
                    pnl=float(pos.unrealized_pl),
                    pnl_pct=float(pos.unrealized_plpc)
                )
                positions.append(position)
            
            return positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise
    
    async def place_order(self, order: Order) -> str:
        """下单"""
        try:
            alpaca_order = self.client.submit_order(
                symbol=order.symbol,
                qty=order.quantity,
                side=order.side.lower(),
                type=order.order_type.lower(),
                time_in_force='day',
                limit_price=order.price if order.order_type == 'LIMIT' else None
            )
            
            logger.info(f"Order placed: {alpaca_order.id}")
            return alpaca_order.id
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise
    
    async def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        try:
            self.client.cancel_order(order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return False
    
    async def get_market_data(self, symbol: str) -> Dict:
        """获取市场数据"""
        try:
            quote = self.client.get_last_quote(symbol)
            return {
                'symbol': symbol,
                'bid': float(quote.bid_price),
                'ask': float(quote.ask_price),
                'bid_size': float(quote.bid_size),
                'ask_size': float(quote.ask_size),
                'timestamp': quote.timestamp
            }
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            raise


class BinanceAPI(BrokerAPI):
    """币安交易所 API"""
    
    def __init__(self, api_key: str, secret_key: str):
        self.api_key = api_key
        self.secret_key = secret_key
        self.client = None
    
    async def connect(self):
        """连接到币安"""
        try:
            from binance.client import Client
            self.client = Client(self.api_key, self.secret_key)
            logger.info("Connected to Binance")
        except Exception as e:
            logger.error(f"Failed to connect to Binance: {e}")
            raise
    
    async def disconnect(self):
        """断开连接"""
        if self.client:
            await self.client.close_connection()
        self.client = None
        logger.info("Disconnected from Binance")
    
    async def get_account(self) -> Account:
        """获取账户信息"""
        try:
            account_info = self.client.get_account()
            positions = await self.get_positions()
            
            total_balance = sum(float(asset['free']) + float(asset['locked']) 
                              for asset in account_info['balances'])
            
            return Account(
                balance=total_balance,
                available_balance=sum(float(asset['free']) 
                                     for asset in account_info['balances']),
                total_value=total_balance,
                positions=positions,
                orders=[]
            )
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            raise
    
    async def get_positions(self) -> List[Position]:
        """获取头寸"""
        try:
            positions_data = self.client.get_account()
            positions = []
            
            for asset in positions_data['balances']:
                if float(asset['free']) > 0 or float(asset['locked']) > 0:
                    symbol = asset['asset'] + 'USDT'
                    try:
                        ticker = self.client.get_symbol_info(symbol)
                        current_price = float(self.client.get_symbol_ticker(symbol=symbol)['price'])
                        
                        quantity = float(asset['free']) + float(asset['locked'])
                        position = Position(
                            symbol=symbol,
                            quantity=quantity,
                            entry_price=current_price,
                            current_price=current_price,
                            pnl=0,
                            pnl_pct=0
                        )
                        positions.append(position)
                    except:
                        pass
            
            return positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise
    
    async def place_order(self, order: Order) -> str:
        """下单"""
        try:
            binance_order = self.client.order_limit_buy(
                symbol=order.symbol,
                quantity=order.quantity,
                price=order.price
            ) if order.side == 'BUY' else self.client.order_limit_sell(
                symbol=order.symbol,
                quantity=order.quantity,
                price=order.price
            )
            
            logger.info(f"Order placed: {binance_order['orderId']}")
            return str(binance_order['orderId'])
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise
    
    async def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        try:
            self.client.cancel_order(orderId=int(order_id))
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return False
    
    async def get_market_data(self, symbol: str) -> Dict:
        """获取市场数据"""
        try:
            ticker = self.client.get_symbol_ticker(symbol=symbol)
            return {
                'symbol': symbol,
                'price': float(ticker['price']),
                'timestamp': datetime.now()
            }
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            raise


class OKXExchangeAPI(BrokerAPI):
    """OKX 交易所 API"""
    
    def __init__(self, api_key: str, secret_key: str, passphrase: str):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.client = None
    
    async def connect(self):
        """连接到 OKX"""
        try:
            import okx.Account as Account
            import okx.Trade as Trade
            
            self.account_api = Account.AccountAPI(
                self.api_key, self.secret_key, self.passphrase
            )
            self.trade_api = Trade.TradeAPI(
                self.api_key, self.secret_key, self.passphrase
            )
            logger.info("Connected to OKX")
        except Exception as e:
            logger.error(f"Failed to connect to OKX: {e}")
            raise
    
    async def disconnect(self):
        """断开连接"""
        self.client = None
        logger.info("Disconnected from OKX")
    
    async def get_account(self) -> Account:
        """获取账户信息"""
        try:
            account_info = self.account_api.get_account_balance()
            positions = await self.get_positions()
            
            total_balance = sum(float(asset['totalEq']) 
                              for asset in account_info['data'])
            
            return Account(
                balance=total_balance,
                available_balance=total_balance,
                total_value=total_balance,
                positions=positions,
                orders=[]
            )
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            raise
    
    async def get_positions(self) -> List[Position]:
        """获取头寸"""
        try:
            positions_data = self.account_api.get_positions()
            positions = []
            
            for pos in positions_data['data']:
                position = Position(
                    symbol=pos['instId'],
                    quantity=float(pos['pos']),
                    entry_price=float(pos['avgPx']),
                    current_price=float(pos['markPx']),
                    pnl=float(pos['upl']),
                    pnl_pct=float(pos['uplRatio'])
                )
                positions.append(position)
            
            return positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise
    
    async def place_order(self, order: Order) -> str:
        """下单"""
        try:
            okx_order = self.trade_api.place_order(
                instId=order.symbol,
                tdMode='cash',
                side=order.side.lower(),
                ordType=order.order_type.lower(),
                sz=str(order.quantity),
                px=str(order.price)
            )
            
            logger.info(f"Order placed: {okx_order['data'][0]['ordId']}")
            return okx_order['data'][0]['ordId']
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise
    
    async def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        try:
            self.trade_api.cancel_order(ordId=order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return False
    
    async def get_market_data(self, symbol: str) -> Dict:
        """获取市场数据"""
        try:
            import okx.MarketData as MarketData
            market_api = MarketData.MarketAPI()
            ticker = market_api.get_ticker(symbol)
            
            return {
                'symbol': symbol,
                'price': float(ticker['data'][0]['last']),
                'bid': float(ticker['data'][0]['bidPx']),
                'ask': float(ticker['data'][0]['askPx']),
                'timestamp': datetime.now()
            }
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            raise


class GateIOAPI(BrokerAPI):
    """Gate.io 交易所 API"""
    
    def __init__(self, api_key: str, secret_key: str):
        self.api_key = api_key
        self.secret_key = secret_key
        self.client = None
    
    async def connect(self):
        """连接到 Gate.io"""
        try:
            from gate_api import ApiClient, Configuration
            config = Configuration(api_key=self.api_key, api_secret=self.secret_key)
            self.client = ApiClient(config)
            logger.info("Connected to Gate.io")
        except Exception as e:
            logger.error(f"Failed to connect to Gate.io: {e}")
            raise
    
    async def disconnect(self):
        """断开连接"""
        self.client = None
        logger.info("Disconnected from Gate.io")
    
    async def get_account(self) -> Account:
        """获取账户信息"""
        try:
            from gate_api import WalletApi
            wallet_api = WalletApi(self.client)
            balances = wallet_api.list_balances()
            
            total_balance = sum(float(b.available) + float(b.locked) 
                              for b in balances)
            
            positions = await self.get_positions()
            
            return Account(
                balance=total_balance,
                available_balance=sum(float(b.available) for b in balances),
                total_value=total_balance,
                positions=positions,
                orders=[]
            )
        except Exception as e:
            logger.error(f"Failed to get account: {e}")
            raise
    
    async def get_positions(self) -> List[Position]:
        """获取头寸"""
        try:
            from gate_api import SpotApi
            spot_api = SpotApi(self.client)
            accounts = spot_api.list_accounts()
            
            positions = []
            for account in accounts:
                if float(account.available) > 0 or float(account.locked) > 0:
                    position = Position(
                        symbol=account.currency,
                        quantity=float(account.available) + float(account.locked),
                        entry_price=0,
                        current_price=0,
                        pnl=0,
                        pnl_pct=0
                    )
                    positions.append(position)
            
            return positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            raise
    
    async def place_order(self, order: Order) -> str:
        """下单"""
        try:
            from gate_api import SpotApi, Order as GateOrder
            spot_api = SpotApi(self.client)
            
            gate_order = GateOrder(
                currency_pair=order.symbol,
                side=order.side.lower(),
                amount=str(order.quantity),
                price=str(order.price),
                type='limit'
            )
            
            result = spot_api.create_order(gate_order)
            logger.info(f"Order placed: {result.id}")
            return str(result.id)
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise
    
    async def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        try:
            from gate_api import SpotApi
            spot_api = SpotApi(self.client)
            spot_api.cancel_order(order_id)
            logger.info(f"Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order: {e}")
            return False
    
    async def get_market_data(self, symbol: str) -> Dict:
        """获取市场数据"""
        try:
            from gate_api import SpotApi
            spot_api = SpotApi(self.client)
            ticker = spot_api.get_ticker(symbol)
            
            return {
                'symbol': symbol,
                'price': float(ticker.last),
                'bid': float(ticker.bid),
                'ask': float(ticker.ask),
                'timestamp': datetime.now()
            }
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            raise


class BrokerFactory:
    """券商工厂"""
    
    _brokers = {
        'alpaca': AlpacaAPI,
        'binance': BinanceAPI,
        'okx': OKXExchangeAPI,
        'gateio': GateIOAPI,
    }
    
    @classmethod
    def create_broker(cls, broker_name: str, **kwargs) -> BrokerAPI:
        """创建券商实例"""
        broker_class = cls._brokers.get(broker_name.lower())
        if not broker_class:
            raise ValueError(f"Unknown broker: {broker_name}")
        
        return broker_class(**kwargs)
    
    @classmethod
    def register_broker(cls, name: str, broker_class: type):
        """注册新的券商"""
        cls._brokers[name.lower()] = broker_class

