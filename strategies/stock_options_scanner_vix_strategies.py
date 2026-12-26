"""
strategies/stock_options_scanner_vix_strategies.py

VIX-gated twins of the stock-option scanners RT and FLOW (PAPER only).

Added 2026-11-27. Each twin is the unchanged RT / FLOW strategy with one
extra entry rule: a new trade is allowed only while INDIA VIX is at least
VIX_GATE_PCT % above its 09:15 open (vix_chg_open_pct, see core/vix_tracker.py).
The check runs after the existing entry gate / option-context checks; exits
are never affected. Missing VIX data blocks the entry.

WHY: the 2026-11-25 study (Nov 2-25, 14 sessions) found the VIX rise from
the open was the best predictor of RT/FLOW P&L; as a per-trade gate at +2%,
FLOW kept 68 trades for +68k and skipped 48 for -12k. The user chose a
looser +1% threshold. The originals keep running ungated, so the two CSVs
give a same-day, same-signal comparison from 2026-11-30 onward.

Blocked signals are logged to the *_signals.csv with event=VIX_BLOCK
(FLOW: throttled to one row per stock per minute).
"""

from strategies.stock_options_scanner_realtime_strategy import StockOptionsScannerRealtimeStrategy
from strategies.stock_options_scanner_orderflow_strategy import StockOptionsScannerOrderflowStrategy

VIX_GATE_PCT = 1.0


class StockOptionsScannerRealtimeVixStrategy(StockOptionsScannerRealtimeStrategy):
    STRAT_NAME   = "STOCK_OPT_SCANNER_RT_VIX"
    CSV_FILE     = "stock_opt_scanner_rt_vix_trades.csv"
    VIX_GATE_PCT = VIX_GATE_PCT


class StockOptionsScannerOrderflowVixStrategy(StockOptionsScannerOrderflowStrategy):
    STRAT_NAME   = "STOCK_OPT_SCANNER_FLOW_VIX"
    CSV_FILE     = "stock_opt_scanner_flow_vix_trades.csv"
    VIX_GATE_PCT = VIX_GATE_PCT
