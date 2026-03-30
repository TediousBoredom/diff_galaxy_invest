"""
DiffWorldFinance REST API 服务器
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime
from typing import Dict, Any
import logging

from system import DiffWorldFinanceSystem
from config.production import get_config

# 初始化
app = Flask(__name__)
CORS(app)
config = get_config()
logger = logging.getLogger(__name__)

# 全局系统实例
system = None


def initialize_system():
    """初始化系统"""
    global system
    try:
        system = DiffWorldFinanceSystem('config/default.yaml')
        logger.info("DiffWorldFinance system initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        raise


@app.before_request
def before_request():
    """请求前处理"""
    if system is None:
        initialize_system()


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })


@app.route('/api/v1/market/analyze', methods=['POST'])
def analyze_market():
    """分析市场"""
    try:
        data = request.get_json()
        
        # 获取市场数据
        market_data = np.array(data.get('market_data', []))
        prices = np.array(data.get('prices', []))
        
        if len(market_data) == 0 or len(prices) == 0:
            return jsonify({'error': 'Invalid market data'}), 400
        
        # 分析市场
        analysis = system.analyze_market(market_data, prices)
        
        return jsonify({
            'status': 'success',
            'analysis': {
                'current_regime': analysis['current_regime'],
                'regime_probs': analysis['regime_probs'].tolist(),
                'causal_matrix': analysis['causal_matrix'].tolist(),
            },
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error analyzing market: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/signals/generate', methods=['POST'])
def generate_signals():
    """生成交易信号"""
    try:
        data = request.get_json()
        
        # 获取市场数据
        market_data = np.array(data.get('market_data', []))
        prices = np.array(data.get('prices', []))
        
        if len(market_data) == 0:
            return jsonify({'error': 'Invalid market data'}), 400
        
        # 分析市场
        market_analysis = system.analyze_market(market_data, prices)
        
        # 生成信号
        signals = system.generate_signals(market_analysis)
        
        return jsonify({
            'status': 'success',
            'signals': {
                'selected_strategy': signals['selected_strategy']['strategy'],
                'reason': signals['selected_strategy']['reason'],
                'confidence': float(signals['selected_strategy'].get('confidence', 0)),
            },
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error generating signals: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/portfolio/optimize', methods=['POST'])
def optimize_portfolio():
    """优化投资组合"""
    try:
        data = request.get_json()
        
        expected_returns = np.array(data.get('expected_returns', []))
        cov_matrix = np.array(data.get('cov_matrix', []))
        
        if len(expected_returns) == 0 or len(cov_matrix) == 0:
            return jsonify({'error': 'Invalid portfolio data'}), 400
        
        # 优化投资组合
        result = system.optimize_portfolio(expected_returns, cov_matrix)
        
        return jsonify({
            'status': 'success',
            'optimization': {
                'mean_variance': {
                    'weights': result['mean_variance']['weights'].tolist(),
                    'expected_return': float(result['mean_variance']['expected_return']),
                    'std_dev': float(result['mean_variance']['std_dev']),
                    'sharpe_ratio': float(result['mean_variance']['sharpe_ratio']),
                },
                'risk_parity': {
                    'weights': result['risk_parity']['weights'].tolist(),
                    'std_dev': float(result['risk_parity']['std_dev']),
                }
            },
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error optimizing portfolio: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/risk/calculate', methods=['POST'])
def calculate_risk():
    """计算风险指标"""
    try:
        data = request.get_json()
        
        returns = np.array(data.get('returns', []))
        equity_curve = np.array(data.get('equity_curve', []))
        
        if len(returns) == 0 or len(equity_curve) == 0:
            return jsonify({'error': 'Invalid risk data'}), 400
        
        # 计算风险
        risk_metrics = system.manage_risk(returns, equity_curve)
        
        return jsonify({
            'status': 'success',
            'risk_metrics': {
                'var_95': float(risk_metrics['var_95']),
                'cvar_95': float(risk_metrics['cvar_95']),
                'max_drawdown': float(risk_metrics['max_drawdown']),
                'sortino_ratio': float(risk_metrics['sortino_ratio']),
            },
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error calculating risk: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/backtest/run', methods=['POST'])
def run_backtest():
    """运行回测"""
    try:
        data = request.get_json()
        
        market_data = np.array(data.get('market_data', []))
        prices = np.array(data.get('prices', []))
        
        if len(market_data) == 0 or len(prices) == 0:
            return jsonify({'error': 'Invalid backtest data'}), 400
        
        # 运行回测
        results = system.run_backtest(market_data, prices)
        
        # 转换结果为可序列化的格式
        serializable_results = {}
        for strategy_name, result in results.items():
            serializable_results[strategy_name] = {
                'total_return': float(result['total_return']),
                'sharpe_ratio': float(result['sharpe_ratio']),
                'max_drawdown': float(result['max_drawdown']),
                'num_trades': len(result['trades']),
            }
        
        return jsonify({
            'status': 'success',
            'backtest_results': serializable_results,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error running backtest: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/inference/objective', methods=['POST'])
def objective_inference():
    """目的性推理"""
    try:
        data = request.get_json()
        
        market_state = np.array(data.get('market_state', []))
        objective = data.get('objective', 'profit_maximize')
        
        if len(market_state) == 0:
            return jsonify({'error': 'Invalid market state'}), 400
        
        # 运行推理
        if objective == 'profit_maximize':
            result = system.inference_engine.infer_profit_maximize(market_state)
        elif objective == 'high_freq_double':
            result = system.inference_engine.infer_high_freq_double(market_state)
        elif objective == 'full_position_bottom':
            result = system.inference_engine.infer_full_position_bottom(market_state)
        elif objective == 'short_at_peak':
            result = system.inference_engine.infer_short_at_peak(market_state)
        else:
            return jsonify({'error': 'Unknown objective'}), 400
        
        # 转换结果
        serializable_result = {}
        for key, value in result.items():
            if isinstance(value, np.ndarray):
                serializable_result[key] = value.tolist()
            elif isinstance(value, (np.floating, float)):
                serializable_result[key] = float(value)
            elif isinstance(value, (np.integer, int)):
                serializable_result[key] = int(value)
            else:
                serializable_result[key] = value
        
        return jsonify({
            'status': 'success',
            'inference': serializable_result,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error in objective inference: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/config', methods=['GET'])
def get_system_config():
    """获取系统配置"""
    try:
        config_dict = config.to_dict()
        
        return jsonify({
            'status': 'success',
            'config': config_dict,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        logger.error(f"Error getting config: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/v1/status', methods=['GET'])
def get_system_status():
    """获取系统状态"""
    try:
        return jsonify({
            'status': 'running',
            'system_initialized': system is not None,
            'timestamp': datetime.now().isoformat(),
            'config': {
                'strategies': config.STRATEGIES,
                'market_regimes': config.MARKET_REGIMES,
                'initial_capital': config.TRADING_INITIAL_CAPITAL,
            }
        })
    
    except Exception as e:
        logger.error(f"Error getting status: {e}")
        return jsonify({'error': str(e)}), 500


@app.errorhandler(404)
def not_found(error):
    """404 错误处理"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    """500 错误处理"""
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # 初始化系统
    initialize_system()
    
    # 启动服务器
    app.run(
        host=config.API_HOST,
        port=config.API_PORT,
        debug=config.API_DEBUG
    )

