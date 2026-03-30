"""
DiffWorldFinance 生产部署配置
"""

import os
import logging
from typing import Dict, Any


# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/diffworldfinance.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class ProductionConfig:
    """生产环境配置"""
    
    # 数据配置
    DATA_SYMBOLS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    DATA_START_DATE = '2020-01-01'
    DATA_END_DATE = None  # 使用当前日期
    DATA_LOOKBACK_WINDOW = 252  # 一年的交易日
    
    # 模型配置
    MODEL_FEATURE_DIM = 50
    MODEL_CONDITION_DIM = 128
    MODEL_HIDDEN_DIM = 256
    MODEL_NUM_STEPS = 1000
    MODEL_OBJECTIVE_DIM = 128
    
    # 训练配置
    TRAINING_BATCH_SIZE = 64
    TRAINING_NUM_EPOCHS = 200
    TRAINING_LEARNING_RATE = 1e-3
    TRAINING_DEVICE = 'cuda'
    TRAINING_CHECKPOINT_DIR = './checkpoints'
    
    # 交易配置
    TRADING_INITIAL_CAPITAL = 1000000.0
    TRADING_MAX_POSITION_SIZE = 0.1  # 最大头寸占资本的 10%
    TRADING_RISK_PER_TRADE = 0.02  # 每笔交易风险 2%
    TRADING_STOP_LOSS_PCT = 0.05  # 止损 5%
    
    # 风险管理配置
    RISK_VAR_CONFIDENCE = 0.95
    RISK_MAX_DRAWDOWN_LIMIT = -0.20  # 最大回撤限制 20%
    RISK_KELLY_FRACTION = 0.25  # Kelly 准则的分数
    
    # 策略配置
    STRATEGIES = [
        'profit_maximize',
        'high_freq_double',
        'full_position_bottom',
        'short_at_peak'
    ]
    
    # 市场制度配置
    MARKET_REGIMES = [
        'trending_up',
        'trending_down',
        'volatile',
        'mean_reversion'
    ]
    
    # API 配置
    API_HOST = '0.0.0.0'
    API_PORT = 8000
    API_DEBUG = False
    
    # 数据库配置
    DB_HOST = 'localhost'
    DB_PORT = 5432
    DB_NAME = 'diffworldfinance'
    DB_USER = 'postgres'
    DB_PASSWORD = os.getenv('DB_PASSWORD', 'password')
    
    # Redis 配置
    REDIS_HOST = 'localhost'
    REDIS_PORT = 6379
    REDIS_DB = 0
    
    # 监控配置
    MONITORING_ENABLED = True
    MONITORING_INTERVAL = 300  # 5 分钟
    
    # 告警配置
    ALERT_EMAIL = os.getenv('ALERT_EMAIL', 'admin@example.com')
    ALERT_SLACK_WEBHOOK = os.getenv('ALERT_SLACK_WEBHOOK', '')
    
    @classmethod
    def to_dict(cls) -> Dict[str, Any]:
        """转换为字典"""
        return {
            key: getattr(cls, key)
            for key in dir(cls)
            if not key.startswith('_') and key.isupper()
        }


class DevelopmentConfig(ProductionConfig):
    """开发环境配置"""
    
    DATA_SYMBOLS = ['AAPL']
    DATA_LOOKBACK_WINDOW = 60
    
    MODEL_FEATURE_DIM = 10
    MODEL_CONDITION_DIM = 64
    MODEL_HIDDEN_DIM = 128
    
    TRAINING_BATCH_SIZE = 32
    TRAINING_NUM_EPOCHS = 10
    TRAINING_DEVICE = 'cpu'
    
    TRADING_INITIAL_CAPITAL = 100000.0
    
    API_DEBUG = True
    
    MONITORING_ENABLED = False


class TestingConfig(ProductionConfig):
    """测试环境配置"""
    
    DATA_SYMBOLS = ['AAPL']
    DATA_LOOKBACK_WINDOW = 30
    
    MODEL_FEATURE_DIM = 5
    MODEL_CONDITION_DIM = 32
    MODEL_HIDDEN_DIM = 64
    
    TRAINING_BATCH_SIZE = 16
    TRAINING_NUM_EPOCHS = 1
    TRAINING_DEVICE = 'cpu'
    
    TRADING_INITIAL_CAPITAL = 10000.0
    
    API_DEBUG = True
    
    MONITORING_ENABLED = False


def get_config(env: str = None) -> ProductionConfig:
    """获取配置"""
    if env is None:
        env = os.getenv('ENV', 'development')
    
    config_map = {
        'production': ProductionConfig,
        'development': DevelopmentConfig,
        'testing': TestingConfig,
    }
    
    config_class = config_map.get(env, DevelopmentConfig)
    logger.info(f"Using {env} configuration: {config_class.__name__}")
    
    return config_class()

