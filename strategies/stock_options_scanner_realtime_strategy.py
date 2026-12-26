"""
strategies/stock_options_scanner_realtime_strategy.py

STOCK_OPT_SCANNER_RT — multi-stock option buyer, REAL-TIME VOLUME-SURGE ENTRY.

This is a NEW, separate strategy. V1 (stock_options_scanner_strategy.py) is
left completely unmodified and keeps running unchanged as the reference
implementation with its original bar-close entry. Only the ENTRY LOGIC
differs here — universe, liquidity gates, sizing and the exit ladder are
the same mechanisms V1 uses after its 2026-08-28 fixes.

═══════════════════════════════════════════════════════════════════════════
  WHAT THIS IS
═══════════════════════════════════════════════════════════════════════════

Every other strategy in this repo trades ONE underlying and holds ONE
position. This one scans ~15 liquid F&O stocks simultaneously and can hold
several positions at once, buying an ATM CE or PE on whichever stock shows
a volume-confirmed directional thrust, and exiting for a rupee-denominated
profit between CFG["target_rs_min"] and CFG["target_rs_max"].


═══════════════════════════════════════════════════════════════════════════
  DESIGN DECISIONS — read before changing anything
═══════════════════════════════════════════════════════════════════════════

1. WHY IT SCANS STOCKS, NOT OPTIONS
   The obvious design is "watch every option and buy the one that moves".
   It is not implementable here:
     • Kite's WebSocket caps around 3000 tokens per connection. 15 stocks
       x ~40 listed strikes x 2 types = 1200 tokens for the universe alone,
       and that is before WsPCR's ~42 index strikes and every other
       strategy's legs. A 30-stock universe blows the cap outright.
     • The VPS is single-core. Every one of those tokens is a tick storm
       through _on_ticks() and a Python callback per strategy.
     • Option premium is a derived, laggy, noisy view of the underlying.
       Volume "in a direction" is a property OF THE STOCK.

   So: subscribe the 15 NSE equity tokens (15 tokens), decide direction on
   the stock, and only then subscribe the ONE option leg we intend to buy.
   Peak token usage is 15 + max_open_positions. The option is checked for
   liquidity at entry — which is where a liquidity check actually matters.

2. WHY IT IS PAPER-ONLY (and cannot simply be flipped live)
   OrderRouter holds a SINGLE global live slot (`_slot_owner`, one string).
   Two live positions at once are structurally impossible with that router,
   and SPIKE currently owns the slot. This strategy therefore never calls
   acquire_slot() — it manages its own position book. Setting
   LIVE_MODE = True without first making OrderRouter multi-slot would let
   this strategy fight SPIKE for the slot and lose, silently.

3. WHY THE TARGET IS IN RUPEES, NOT POINTS
   Every other strategy uses point targets because index lot sizes are
   fixed. Stock lot sizes are not: RELIANCE 500, SBIN 1500, TATAMOTORS 1425.
   One premium point is Rs 500 on one and Rs 1500 on another. A Rs 500
   target therefore means 1.0 point on RELIANCE and 0.33 points on SBIN —
   and 0.33 points is INSIDE the bid-ask spread, i.e. unreachable.
   _feasibility_check() rejects exactly those trades before entry. This is
   the single most important gate in the file.

4. WHY THE UPPER TARGET IS A CAP, NOT A LIMIT ORDER
   Rs 5000 on one lot is a large premium move (10 pts on RELIANCE, 3.3 on
   SBIN) and a hard take-profit that size would mostly end in time-stops.
   Instead: exit the base target at Rs target_rs_min unless the trade is
   already running, in which case trail toward the cap and hard-exit at
   target_rs_max.

5. TIMEFRAME: 3-MINUTE
   1-minute bars on single stocks are mostly spread noise and produce
   volume spikes on single block trades. 5-minute gives ~75 bars a day
   and is too slow to reach a Rs 500 target before the move is over.
   3-minute is the compromise: ~125 bars/session, enough volume per bar
   for the ratio test to mean something, fast enough that a thrust is
   still live when the option leg gets subscribed.

6. COSTS
   core/costs.py's index model (SPREAD_CAP_PTS=8, 1.2% of premium) badly
   understates stock options. This file uses core.costs.effective_spread()
   / stock_round_trip_cost_pts(), which prefer the REAL top-of-book spread
   from MODE_FULL depth and fall back to a 3.5% model.

7. WHAT IS NOT VALIDATED
   There is zero stock-option history in Trading_data — every backtest in
   this repo is index-only. Nothing here has been tested against real
   fills. It is a blind paper strategy until it has collected its own data.


═══════════════════════════════════════════════════════════════════════════
  ENTRY LOGIC — real-time volume surge, evaluated on EVERY tick
═══════════════════════════════════════════════════════════════════════════
  V1 waits for a 3-minute bar to CLOSE before checking anything — a move
  starting mid-bar isn't acted on for up to 3 minutes. This strategy checks
  two conditions on every incoming tick, against a rolling window, so it
  reacts within seconds of the move starting instead of at the next bar
  boundary:

   1. VOLUME SURGE   volume traded in the last 15s >= 3x the stock's own
                     normal pace for a window that length
   2. VELOCITY       |% price change| over that same 15s >= 0.10%, sign
                     picks the side (up -> CE, down -> PE)

  Both are raw tick-stream measurements — no smoothing, no waiting for a
  candle to finish. That is what makes them LEADING rather than lagging;
  stochastic/RSI/MACD are all built from closes and by construction turn
  only after price has already turned.

  confirm_mode="one_confirm" (default) needs a second same-direction
  sample within 20s before it acts — filters a single noisy print at the
  cost of a few seconds. See the worked example below.

  Then, once the option leg's first tick arrives (option gates):
   6. PREMIUM     ltp within [prem_min, prem_max]
   7. SPREAD      (ask-bid) <= max(max_spread_pct x ltp, max_spread_abs)
   8. DEPTH       ask_qty >= depth_mult (2x) x our quantity
   9. VOLUME/OI   day volume >= min_opt_volume_lots x lot, oi >= min_oi
  10. FEASIBILITY points needed for target_rs_min <= feas_mult x expected
                  option ATR (stock ATR x ~0.5 ATM delta)
  11. COST        sl_points >= min_sl_to_cost_ratio x round-trip cost

═══════════════════════════════════════════════════════════════════════════
  EXIT LADDER
═══════════════════════════════════════════════════════════════════════════
  Evaluated HIGHEST FIRST on every option tick AND on the heartbeat sweep:

   MAX_TARGET      unrealised >= target_rs_max (5000) — hard exit
   SL_HIT          price <= floor, no rung locked yet
   TRAIL_LOCK_HIT  price <= floor, at least one rung locked
   (lock rung)     no rung locks below target_rs_min (300) any more. First
                   rung needs first_lock_trigger_rs (400) of unrealised
                   profit and locks protect_lock_rs (300); second rung
                   (unreal >= 600) locks second_lock_rs (400); every rung
                   from the third on (unreal >= 900, stepping by
                   target_rs_min) raises the floor to the PREVIOUS rung's
                   trigger value. Floor only moves up, never re-applies a
                   lower rung. There is no fixed take-profit — the ladder is
                   the only thing that caps the exit before target_rs_max.
                   (2026-09-16: removed the old below-300 first rung.)
   EOD             force square-off at close_time

  2026-09-15: replaced the old two-stage lock (protect at target_rs_min,
  arm an ATR trail at trail_arm_rs) with this ratcheting ladder — validated
  against a day of logged trades via the EOD report's Simulation C first
  (86/105 trades reached a rung; simulated swing vs the flat exit was
  roughly +19.7k on that one day). trail_arm_rs / trail_lock_rs /
  trail_atr_mult / min_trail_pts / book_at_base_target are no longer read.

  There is no time stop and no trade-count limit: max_open_positions,
  max_trades_per_stock, max_trades_day and time_stop_min are all None, so
  nothing kills or blocks a trade on age or count. This is a paper strategy
  and a filtered record cannot tell you what the raw signal is worth. The
  stop loss, the Rs 5,000 cap and the EOD square-off are the only exits.
  2026-10-01: T45 added — every trade is closed 45 min after entry
  (t45_exit_min), whatever its P&L, unless SL/TP/EOD closed it first.
  2026-10-10: T45 turned OFF. It cut P&L both in the 13-month spot backtest
  and in the Oct 7-9 replay on recorded option quotes.

  2026-10-10: OPTION-CONTEXT GATE (core/option_context.py), checked after
  the entry gate — NIFTY PCR on the trade's side, NIFTY moving the same way,
  and opposite-side OI building in the stock's own chain. Oct 7-9 RT trades
  replayed on recorded quotes: 81 kept, +Rs570/trade, positive all 3 days.

  NOTE ON THE EOD BUG: the square-off runs BEFORE the trading-window guard
  in _heartbeat(). In spike.py and all four candle-breakout files the
  force-exit sat after `if t < start or t > close: return`, so it was dead
  code and positions were never closed (2026-08-26: SPIKE's 4th trade).
"""

import csv
import logging
import os
import statistics
from collections import deque
from datetime import datetime, time as dtime, timedelta, timezone
from typing import Optional

from core.base_strategy import BaseStrategy
from core.entry_gate import (
    SPOT_EXIT_DEFAULTS, EntryGate, spot_bracket, spot_exit_reason,
)
from core.option_context import OPT_CTX_DEFAULTS, OptionContext
from core.csv_log import append_row
from core.vix_tracker import VIX_FIELDS, VIX_TRADE_FIELDS, VixTracker
from core.costs import (
    effective_spread,
    fixed_costs_rs,
    net_pnl_rs,
    stock_round_trip_cost_pts,
)

log = logging.getLogger("strategy.stock_opt_scanner_rt")

_IST = timezone(timedelta(hours=5, minutes=30))


def _now_ist() -> datetime:
    return datetime.now(tz=_IST).replace(tzinfo=None)


# ── Universe ─────────────────────────────────────────────────────────────────
# 15 most consistently liquid single-stock option chains on NSE. Chosen for
# option-chain depth, not for the stock's cash turnover — a heavily traded
# stock can still have an untradeable option chain. Any name missing from
# the NFO dump on a given day is dropped by StockOptionStore with a warning.
UNIVERSE = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "INFY",
    "TCS", "AXISBANK", "TATASTEEL", "BAJFINANCE",
    "KOTAKBANK", "HINDALCO", "MARUTI", "LT", "ADANIENT",
]


CFG = {
    # ── master switch ────────────────────────────────────────────────────────
    "enabled": True,

    # ── session windows (IST) ────────────────────────────────────────────────
    "start_time":      dtime(9, 30),   # skip the first 15 min of open chaos
    "last_entry_time": dtime(14, 45),
    "close_time":      dtime(15, 15),  # force square-off
    # Hour 10 was -20,919 across 132 entries roster-wide in the 56-session
    # study. Kept as a switch rather than a hard rule since that finding is
    # from index strategies, not stocks.
    "avoid_hours":     (),             # e.g. (10,) to re-enable the block

    # ── SIGNAL: real-time volume surge (leading, tick-level) ─────────────────
    "surge_window_sec":     15,   # was 30 (2026-09-03): shrunk to catch moves earlier
    "surge_mult":          2.0,   # window volume vs the stock's normal pace
    "min_roc_pct":        0.10,   # was 0.15 (2026-09-03): catch smaller moves earlier
    "confirm_mode":  "immediate",  # "immediate" | "one_confirm" (was "one_confirm")
    "confirm_window_sec":   15,
    "surge_cooldown_sec":  120,   # one entry per surge, per stock

    "require_breakout":  False,   # optional structural filters — OFF: they add lag
    # 2026-09-28: market-context entry gate (core/entry_gate.py, mode
    # "rs_range"): RS >= 0.1% vs NIFTY AND day range >= 12x ATR14. On real option
    # candles for all 1201 live RT trades: 485 kept, +Rs 92k (vs -Rs 190k
    # actual), both halves positive, 8/13 days, 47% of winners kept.
    # Set require_entry_gate False to go back to the raw trigger.
    "require_entry_gate": True,
    "gate_mode":          "rs_range",
    "gate_rs_min_pct":    0.1,  # stock move from open minus NIFTY's, signal direction
    "gate_range_min_atr":    12.0,  # day high-low so far >= this x 1-min ATR14
    "require_vwap_align": False,
    # 2026-10-10: option-chain confirmation (PCR + NIFTY direction + opposite
    # OI build-up), checked after the entry gate. False = old behaviour.
    "require_opt_ctx":    True,
    "opt_ctx":            dict(OPT_CTX_DEFAULTS),

    # ── bar mechanics (still used for the volume baseline / ATR) ─────────────
    "bar_minutes":      3,
    "min_bars":         5,
    "breakout_lookback": 5,
    "vol_avg_bars":     20,
    "atr_bars":         4,

    # ── option selection ─────────────────────────────────────────────────────
    "atm_offset_steps": 0,      # 0 = ATM. 1 = one step OTM (cheaper, lower delta)
    "atm_delta":        0.50,   # assumed ATM delta, for the feasibility check
    "opt_tick_wait_s":  20,     # how long to wait for the leg's first tick

    # ── option liquidity gates ───────────────────────────────────────────────
    "prem_min":            5.0,
    "prem_max":            40000.0,
    "max_spread_pct":      0.015,   # 1.5% of premium
    "max_spread_abs":      1.00,    # ...or this many points, whichever larger
    "depth_mult":          2.0,     # was 3.0 (2026-09-03): loosened, was blocking many valid surges
    "min_opt_volume_lots": 200,     # day volume, in lots
    "min_oi":              50000,   # contracts

    # ── sizing / targets (rupees) ────────────────────────────────────────────
    "lots":              1,         # always 1 lot
    "target_rs_min":     300.0,     # ladder rung spacing from the 3rd rung on (rungs at 900, 1200, 1500, ...)
    "trail_arm_rs":      900.0,     # UNUSED — superseded by the 300-ladder below (2026-09-15)
    "target_rs_max":     5000.0,    # hard cap — never hold past this
    "first_lock_trigger_rs": 350.0, # unrealised profit needed before the FIRST rung locks anything (2026-09-16: no lock below target_rs_min any more)
    "protect_lock_rs":   300.0,     # first rung's locked profit = target_rs_min, never less (2026-09-16: was 250)
    "second_lock_rs":    400.0,     # second rung (unreal >= 600) locks this instead of target_rs_min (2026-09-16, new); rung>=3 unchanged, locks the previous rung's trigger
    "trail_lock_rs":     400.0,     # UNUSED — superseded by the 300-ladder below (2026-09-15)
    "trail_atr_mult":    0.50,      # UNUSED — superseded by the 300-ladder below (2026-09-15)
    "min_trail_pts":     0.30,      # UNUSED — superseded by the 300-ladder below (2026-09-15)
    "book_at_base_target": False,   # UNUSED — superseded by the 300-ladder below (2026-09-15)
    "max_loss_rs":       1900.0,   # TEST (entry-quality isolation): SL effectively off — EOD square-off is the real cap now
    "sl_atr_mult":       0.90,      # unused for now — sl_pts is hardcoded to the flat cap below, see _try_fill_pending
    "min_sl_pts":        0.0,       # absolute floor; 0 = let the cost ratio govern
    "feas_mult":         1.20,      # target_pts <= this x expected option ATR
    "min_sl_to_cost_ratio": 0.0,    # SL must be >= 3x the round-trip cost

    # ── exit mode ────────────────────────────────────────────────────────────
    # "spot"   (2026-09-28) SL 2x / TP 3x atr5 on the STOCK price, held to
    #          target/stop/EOD — see core/entry_gate.py. No 30-min check: on
    #          the gated RT trades it cut +92k to +72k. The ladder /
    #          max_loss_rs / t30 settings below are NOT used in this mode.
    # "ladder" the previous rupee ladder exit, unchanged.
    "exit_mode":        "spot",
    "spot_exit":        dict(SPOT_EXIT_DEFAULTS),

    # ── position book ────────────────────────────────────────────────────────
    # PAPER DATA COLLECTION: every count-based trade blocker is off. Same
    # decision made for the candle-breakout strategies on 2026-08-12 — a
    # filtered record cannot tell you what the raw signal is worth.
    # None = unlimited. Set a number to re-enable any of these.
    "max_open_positions":   None,
    "max_trades_per_stock": None,
    "max_trades_day":       None,
    "time_stop_min":        None,   # time stop REMOVED — no trade is killed on age
    "stale_price_sec":      45,     # profit decisions ignore prints older than this
    "t45_exit_min":         None,   # was 45 — off 2026-10-10, it cut P&L in both backtests

    # ── output ───────────────────────────────────────────────────────────────
    "csv_file": "stock_opt_scanner_rt_trades.csv",
}

LIVE_MODE = False   # see design note 2 — do NOT flip without a multi-slot router

# ── entry-confirmation gate ──────────────────────────────────────────────────
# A signal no longer arms an entry immediately. Confirmation is now done on
# freshly-built _CONFIRM_CANDLE_SEC-second candles (own clock, started the
# instant the signal fires — not aligned to the wall-clock second grid)
# rather than on the raw tick stream. Each candle that closes is checked
# against two conditions together:
#   1. COLOR   the candle closed the same color as the signal — green
#              (close > open) for UP, red (close < open) for DOWN
#   2. LEVEL   the candle's close also cleared the reference level set when
#              the signal fired — the price of the very tick that triggered
#              the surge signal ("last tick high/low")
# The first candle to satisfy both confirms the entry. If none does within
# _CONFIRM_TIMEOUT_S seconds (_CONFIRM_TIMEOUT_S / _CONFIRM_CANDLE_SEC
# candles), the signal is dropped and no trade is taken.
_CONFIRM_TIMEOUT_S  = 60
_CONFIRM_CANDLE_SEC = 5


class _StockState:
    """Per-underlying rolling state built from NSE equity ticks."""

    __slots__ = (
        "sym", "token", "bars", "cur", "last_cum_vol",
        "vwap_pv", "vwap_v", "trades_today", "last_signal_bar",
        "ticks", "surge_pending", "last_surge_ts",
    )

    def __init__(self, sym: str, token: int):
        self.sym             = sym
        self.token           = token
        self.bars            = deque(maxlen=60)   # closed bars
        self.cur             = None               # bar under construction
        self.last_cum_vol    = None               # last volume_traded seen
        self.vwap_pv         = 0.0
        self.vwap_v          = 0.0
        self.trades_today    = 0
        self.last_signal_bar = None

        # Tick ring buffer for the real-time surge detector: (ts, price, dvol).
        self.ticks           = deque(maxlen=4000)
        self.surge_pending   = None
        self.last_surge_ts   = None

    # ── VWAP ─────────────────────────────────────────────────────────────────
    def vwap(self) -> Optional[float]:
        return (self.vwap_pv / self.vwap_v) if self.vwap_v > 0 else None

    # ── indicators over closed bars ──────────────────────────────────────────
    def atr(self, n: int) -> Optional[float]:
        if len(self.bars) < n:
            return None
        rs = [b["h"] - b["l"] for b in list(self.bars)[-n:]]
        return sum(rs) / len(rs) if rs else None

    def avg_volume(self, n: int) -> Optional[float]:
        if len(self.bars) < 3:
            return None
        vols = [b["v"] for b in list(self.bars)[-n:] if b["v"] > 0]
        return (sum(vols) / len(vols)) if vols else None

    def prior_high(self, n: int) -> Optional[float]:
        bl = list(self.bars)[-(n + 1):-1]
        return max(b["h"] for b in bl) if bl else None

    def prior_low(self, n: int) -> Optional[float]:
        bl = list(self.bars)[-(n + 1):-1]
        return min(b["l"] for b in bl) if bl else None

    # ── real-time surge measurement ──────────────────────────────────────────

    def atr_or_est(self, n: int) -> Optional[float]:
        a = self.atr(n)
        if a:
            return a
        if len(self.bars) >= 3:
            return self.atr(len(self.bars))
        return None

    def window_stats(self, ts, window_sec: int):
        if not self.ticks:
            return None, None, None
        cutoff = ts - timedelta(seconds=window_sec)
        vol = 0
        first_price = None
        for t, px, dv in self.ticks:
            if t < cutoff:
                continue
            if first_price is None:
                first_price = px
            vol += dv
        if first_price is None:
            return None, None, None
        now_price = self.ticks[-1][1]
        if self.ticks[0][0] > cutoff:
            return None, None, None
        roc = ((now_price - first_price) / first_price * 100.0) if first_price else 0.0
        return vol, roc, now_price

    def baseline_window_volume(self, window_sec: int, bar_minutes: int, n_bars: int):
        avg_bar = self.avg_volume(n_bars)
        if not avg_bar:
            return None
        return avg_bar * (window_sec / float(bar_minutes * 60))


class StockOptionsScannerRealtimeStrategy(BaseStrategy):
    """
    Multi-stock option buyer. Registered with INDEX_TOKEN = None so it
    receives BankNifty index ticks — used ONLY as a housekeeping heartbeat
    (see _heartbeat). All real work happens in on_option_tick(), which
    receives this strategy's privately-owned tokens.
    """

    INDEX_TOKEN = None
    LIVE_MODE   = LIVE_MODE
    # Overridden by the *_VIX variants (strategies/stock_options_scanner_vix_strategies.py)
    STRAT_NAME   = "STOCK_OPT_SCANNER_RT"
    CSV_FILE     = CFG["csv_file"]
    VIX_GATE_PCT = None     # None = no VIX gate; else min % VIX rise vs 09:15 open at entry

    def __init__(self, market_hub):
        super().__init__(market_hub)
        self._gate         = EntryGate(market_hub, {
            "mode":       CFG["gate_mode"],
            "rs_min_pct": CFG["gate_rs_min_pct"],
            "range_min_atr": CFG["gate_range_min_atr"],
        })
        self._ctx          = OptionContext(market_hub, CFG["opt_ctx"])
        self._store        = None                 # StockOptionStore
        self._stocks       = {}                   # token -> _StockState
        self._by_sym       = {}                   # sym   -> _StockState
        self._positions    = {}                   # opt_token -> trade dict
        self._pending      = {}                   # opt_token -> pending entry dict
        self._confirming   = {}                   # stock token -> confirmation-gate dict
        self._completed    = []
        self._today_pnl    = 0.0
        self._trades_today = 0
        self._ready        = False
        self._eod_done     = False
        self._last_hb      = None
        self._vix          = VixTracker(market_hub, self.STRAT_NAME)   # log only

    @property
    def name(self) -> str:
        return self.STRAT_NAME

    # ══════════════════════════════════════════════════════════════════════════
    # PRE-MARKET
    # ══════════════════════════════════════════════════════════════════════════

    def pre_market(self, premarket_data, instruments) -> bool:
        """
        `instruments` here must be a StockOptionStore (see t.py wiring), NOT
        the BankNifty InstrumentStore every other strategy receives.
        """
        if not CFG["enabled"]:
            log.info(f"[{self.name}] disabled via CFG — not running today")
            return False

        from core.instruments import StockOptionStore
        if not isinstance(instruments, StockOptionStore):
            log.error(
                f"[{self.name}] pre_market got {type(instruments).__name__}, "
                f"expected StockOptionStore. Check t.py wiring — this strategy "
                f"needs the stock chain, not the BankNifty chain."
            )
            return False

        self._store = instruments
        universe    = self._store.universe
        if not universe:
            log.error(f"[{self.name}] empty universe after instrument load — skipping day")
            return False

        # Subscribe each underlying's NSE equity token and claim exclusive
        # routing, so 14 other strategies do not get a callback per stock tick.
        for sym in universe:
            tok = self._store.spot_token(sym)
            if not tok:
                continue
            st = _StockState(sym, tok)
            self._stocks[tok] = st
            self._by_sym[sym] = st
            self.subscribe_option(tok)
            self._hub.set_token_owner(tok, self.name)

        self._vix.start()
        self._ready = True
        log.info(
            f"[{self.name}] ready | mode={'LIVE' if LIVE_MODE else 'PAPER'} | "
            f"{len(self._stocks)} underlyings | {CFG['bar_minutes']}-min bars | "
            f"entry gate={CFG['gate_mode'] if CFG['require_entry_gate'] else 'OFF'} | "
            f"exit={CFG['exit_mode']} | "
            f"vix gate={'OFF' if self.VIX_GATE_PCT is None else f'>= +{self.VIX_GATE_PCT}% vs 09:15'}"
        )
        for sym in universe:
            log.info(
                f"[{self.name}]   {sym:<12} lot={self._store.lot_size(sym):<5} "
                f"step={self._store.strike_step(sym)} "
                f"exp={self._store.expiry(sym)} dte={self._store.days_to_expiry(sym)}"
            )
        return True

    # ══════════════════════════════════════════════════════════════════════════
    # HEARTBEAT — driven by BankNifty index ticks
    # ══════════════════════════════════════════════════════════════════════════

    def on_tick(self, price: float, ts: datetime, tick_ts: datetime):
        """
        BankNifty index tick. The index price is irrelevant here; this is used
        purely as a reliable clock for time-stops, stale pending entries and
        the EOD square-off. Index ticks arrive several times a second all
        session, including when a given stock has gone quiet.
        """
        if not self._ready:
            return
        # Throttle: housekeeping once a second is plenty, and this callback
        # fires on every BankNifty tick.
        if self._last_hb and (ts - self._last_hb).total_seconds() < 1.0:
            return
        self._last_hb = ts
        self._heartbeat(ts)

    def on_candle(self, candle: dict, ts: datetime):
        """BankNifty 5-min candle — not used. Stock bars are built internally."""
        return

    def _heartbeat(self, ts: datetime):
        t = ts.time()
        self._vix.update(ts)

        # ── EOD square-off FIRST ─────────────────────────────────────────────
        # Deliberately before any window guard. In spike.py and all four
        # candle-breakout files this block sat after `if t > close_time: return`
        # and was therefore unreachable, leaving positions open overnight.
        if t >= CFG["close_time"]:
            if self._positions and not self._eod_done:
                log.info(f"[{self.name}] EOD square-off: {len(self._positions)} open")
                for tok in list(self._positions.keys()):
                    self._exit(tok, "EOD", ts)
                self._eod_done = True
            self._pending.clear()
            self._confirming.clear()
            return

        # ── expire stale pending entries ─────────────────────────────────────
        for tok in list(self._pending.keys()):
            p = self._pending[tok]
            if (ts - p["ts"]).total_seconds() > CFG["opt_tick_wait_s"]:
                log.info(
                    f"[{self.name}] {p['sym']} {p['opt_symbol']} — no option tick "
                    f"in {CFG['opt_tick_wait_s']}s, abandoning entry (illiquid leg)"
                )
                self._log_signal(ts, p["sym"], "PENDING_TIMEOUT", p["side"],
                                 block="no_option_tick")
                self._drop_pending(tok)

        # ── expire stale entry-confirmation waits ────────────────────────────
        for tok in list(self._confirming.keys()):
            if ts >= self._confirming[tok]["deadline_ts"]:
                self._confirm_expire(tok, ts)

        # ── STOP-LOSS SWEEP (FIX) ────────────────────────────────────────────
        # _manage_position() only runs when the OPTION ticks. Stock options
        # can go minutes between prints, so a leg that stops trading was
        # previously left completely unstopped while the underlying ran
        # against it. The heartbeat rides BankNifty index ticks, which arrive
        # continuously all session, so the stop is now evaluated regardless of
        # whether our own contract has printed.
        for tok in list(self._positions.keys()):
            px = self.get_price(tok)
            if px:
                self._manage_position(tok, px, ts)

        # ── T45: exit every position 45 min after entry, whatever its P&L ────
        # Runs on the heartbeat so a quiet option leg is still closed on time.
        if CFG["t45_exit_min"]:
            for tok in list(self._positions.keys()):
                tr = self._positions[tok]
                if (ts - tr["entry_ts"]).total_seconds() >= CFG["t45_exit_min"] * 60:
                    self._exit(tok, "T45_EXIT", ts)

        # ── time stop ────────────────────────────────────────────────────────
        # Disabled by default (time_stop_min = None). Age alone says nothing
        # about whether a breakout is going to work; killing a flat trade at
        # 25 minutes was removing exactly the delayed continuations the
        # strategy exists to catch. Set an integer to re-enable.
        if CFG["time_stop_min"]:
            for tok in list(self._positions.keys()):
                tr = self._positions[tok]
                age_min = (ts - tr["entry_ts"]).total_seconds() / 60.0
                if age_min >= CFG["time_stop_min"] and not tr["trail_armed"]:
                    self._exit(tok, "TIME_STOP", ts)

    # ══════════════════════════════════════════════════════════════════════════
    # TICK ROUTING — stock spot ticks and option leg ticks both land here
    # ══════════════════════════════════════════════════════════════════════════

    def on_option_tick(self, token: int, price: float, ts: datetime, tick_ts: datetime = None):
        if not self._ready or not price:
            return

        st = self._stocks.get(token)
        if st is not None:
            self._on_spot_tick(st, price, ts, tick_ts or ts)
            return

        if token in self._positions:
            self._manage_position(token, price, ts)
            return

        if token in self._pending:
            self._try_fill_pending(token, price, ts)

    # ── stock spot ticks → 3-minute bars ─────────────────────────────────────

    def _on_spot_tick(self, st: _StockState, price: float, ts: datetime, tick_ts: datetime):
        self._check_confirm(st, price, ts)
        # Volume for the bar comes from the DELTA of the cumulative
        # volume_traded field, not last_traded_quantity. last_traded_quantity
        # is the size of one print and misses everything between two ticks —
        # on a stock receiving several trades per tick interval that
        # undercounts badly, and the whole signal rests on the volume ratio.
        cum = self._hub.last_volume(st.token)
        dv  = 0
        if cum:
            if st.last_cum_vol is not None and cum >= st.last_cum_vol:
                dv = cum - st.last_cum_vol
            st.last_cum_vol = cum

        # session VWAP (real volume weighting — unlike the index proxy)
        if dv > 0:
            st.vwap_pv += price * dv
            st.vwap_v  += dv

        st.ticks.append((tick_ts, price, dv))
        cutoff = tick_ts - timedelta(seconds=CFG["surge_window_sec"] * 3)
        while st.ticks and st.ticks[0][0] < cutoff:
            st.ticks.popleft()

        bstart = self._bar_start(tick_ts)
        cur    = st.cur

        if cur is None:
            st.cur = {"ts": bstart, "o": price, "h": price, "l": price, "c": price, "v": dv}
        elif bstart > cur["ts"]:
            st.bars.append(cur)
            st.cur = {"ts": bstart, "o": price, "h": price, "l": price, "c": price, "v": dv}
        else:
            cur["h"] = max(cur["h"], price)
            cur["l"] = min(cur["l"], price)
            cur["c"] = price
            cur["v"] += dv

        self._gate.update(st.sym, price, ts)

        # LEADING SIGNAL — evaluated on every tick, not on bar close.
        self._evaluate_surge(st, price, ts, tick_ts)

    @staticmethod
    def _bar_start(ts: datetime) -> datetime:
        m = CFG["bar_minutes"]
        return ts.replace(minute=(ts.minute // m) * m, second=0, microsecond=0)

    # ══════════════════════════════════════════════════════════════════════════
    # SIGNAL
    # ══════════════════════════════════════════════════════════════════════════

    # ══════════════════════════════════════════════════════════════════════════
    # LEADING SIGNAL — real-time volume surge (runs on every spot tick)
    # ══════════════════════════════════════════════════════════════════════════

    def _evaluate_surge(self, st: _StockState, price: float, ts: datetime, tick_ts: datetime):
        """
        Two conditions, both measured on the live tick stream — no bar close,
        no smoothing:

          1. VOLUME SURGE   volume in the last surge_window_sec is
                            surge_mult x the stock's own normal pace for a
                            window that length
          2. PRICE VELOCITY |ROC| over the same window >= min_roc_pct; its
                            SIGN picks CE (up) or PE (down)

        confirm_mode="one_confirm" (default) holds the first qualifying
        sample and requires a second, same-direction sample within
        confirm_window_sec before entering — filters single-print spikes at
        the cost of a second or two. "immediate" fires on the first sample.
        """
        t = ts.time()
        if not (CFG["start_time"] <= t <= CFG["last_entry_time"]):
            return
        if ts.hour in CFG["avoid_hours"]:
            return
        if CFG["max_trades_day"] and self._trades_today >= CFG["max_trades_day"]:
            return
        if CFG["max_open_positions"] and \
                len(self._positions) + len(self._pending) >= CFG["max_open_positions"]:
            return
        if CFG["max_trades_per_stock"] and st.trades_today >= CFG["max_trades_per_stock"]:
            return
        if len(st.bars) < CFG["min_bars"]:
            return
        if st.last_surge_ts and \
                (ts - st.last_surge_ts).total_seconds() < CFG["surge_cooldown_sec"]:
            return

        win = CFG["surge_window_sec"]
        vol, roc, now_px = st.window_stats(tick_ts, win)
        if vol is None:
            return
        base = st.baseline_window_volume(win, CFG["bar_minutes"], CFG["vol_avg_bars"])
        if not base:
            return

        ratio = vol / base
        if ratio < CFG["surge_mult"]:
            st.surge_pending = None
            return
        if abs(roc) < CFG["min_roc_pct"]:
            return

        side = "UP" if roc > 0 else "DOWN"

        if CFG["require_breakout"]:
            ph = st.prior_high(CFG["breakout_lookback"])
            pl = st.prior_low(CFG["breakout_lookback"])
            if side == "UP" and (ph is None or price < ph):
                return
            if side == "DOWN" and (pl is None or price > pl):
                return
        if CFG["require_vwap_align"]:
            vwap = st.vwap()
            if vwap:
                if side == "UP" and price < vwap:
                    return
                if side == "DOWN" and price > vwap:
                    return

        meta = {"close": price, "vol_ratio": ratio, "roc": roc, "vwap": st.vwap()}

        if CFG["confirm_mode"] == "one_confirm":
            pend = st.surge_pending
            if pend is None or pend["side"] != side or \
                    (ts - pend["ts"]).total_seconds() > CFG["confirm_window_sec"]:
                st.surge_pending = {"side": side, "ts": ts, "ratio": ratio, "roc": roc}
                self._log_signal(ts, st.sym, "SURGE_PENDING", side, **meta)
                return
            st.surge_pending = None

        st.last_surge_ts = ts
        self._log_signal(ts, st.sym, "SURGE_TRIGGER", side, **meta)
        log.info(
            f"[{self.name}] {st.sym} SURGE {side} @ {price:.2f} — "
            f"vol x{ratio:.1f} over {win}s, ROC {roc:+.2f}%"
        )

        if CFG["require_entry_gate"]:
            ok, why, g = self._gate.check(st.sym, side, price, ts)
            if not ok:
                detail = " ".join(f"{k}={v}" for k, v in g.items())
                self._log_signal(ts, st.sym, "ENTRY_GATE_BLOCK", side,
                                 block=f"{why} {detail}".strip(), **meta)
                return
            log.info(f"[{self.name}] {st.sym} {side} entry gate PASSED {g}")

        if CFG["require_opt_ctx"]:
            ok, why, g = self._ctx.check(st.sym, side, ts)
            if not ok:
                detail = " ".join(f"{k}={v}" for k, v in g.items())
                self._log_signal(ts, st.sym, "OPT_CTX_BLOCK", side,
                                 block=f"{why} {detail}".strip(), **meta)
                return
            log.info(f"[{self.name}] {st.sym} {side} option context PASSED {g}")

        vix_why = self._vix_block()
        if vix_why:
            self._log_signal(ts, st.sym, "VIX_BLOCK", side, block=vix_why, **meta)
            log.info(f"[{self.name}] {st.sym} {side} blocked by VIX gate: {vix_why}")
            return

        atr = st.atr_or_est(CFG["atr_bars"])
        if atr is None:
            self._log_signal(ts, st.sym, "NO_ATR", side, block="insufficient_bars")
            return
        self._start_confirm(st, side, price, atr, ts, meta)

    # ══════════════════════════════════════════════════════════════════════════
    # ENTRY — stage 0: confirmation gate (do not enter immediately)
    # ══════════════════════════════════════════════════════════════════════════

    def _start_confirm(self, st: _StockState, side: str, spot: float,
                        stock_atr: float, ts: datetime, meta: dict):
        """
        Signal fired, but the entry is not armed yet. `spot` — the price of
        the very tick that triggered the surge — is kept as the reference
        ("last tick high/low"). From this instant, _CONFIRM_CANDLE_SEC-
        second candles are built off the live tick stream (own clock —
        bucket 0 starts exactly at `ts`, not the wall-clock second grid).
        The first such candle that both (a) closes the signal's own color
        and (b) closes beyond `spot` calls _arm_entry(). If none does
        within _CONFIRM_TIMEOUT_S seconds, the signal is dropped and no
        trade is taken.
        """
        if st.token in self._confirming:
            return
        self._confirming[st.token] = {
            "st": st, "side": side, "spot": spot, "stock_atr": stock_atr,
            "meta": meta, "ref": spot, "start_ts": ts, "cur5": None,
            "deadline_ts": ts + timedelta(seconds=_CONFIRM_TIMEOUT_S),
        }
        log.info(
            f"[{self.name}] {st.sym} {side} signal @ {spot:.2f} — awaiting "
            f"confirmation via {_CONFIRM_CANDLE_SEC}s candles beyond last tick "
            f"{spot:.2f} (up to {_CONFIRM_TIMEOUT_S}s)"
        )

    def _check_confirm(self, st: _StockState, price: float, ts: datetime):
        c = self._confirming.get(st.token)
        if c is None:
            return
        if ts >= c["deadline_ts"]:
            self._confirm_expire(st.token, ts)
            return

        elapsed = (ts - c["start_ts"]).total_seconds()
        bucket  = c["start_ts"] + timedelta(
            seconds=_CONFIRM_CANDLE_SEC * int(elapsed // _CONFIRM_CANDLE_SEC)
        )
        cur5 = c["cur5"]

        if cur5 is None:
            # first tick of this signal's confirmation window — open candle 1
            c["cur5"] = {"bucket": bucket, "o": price, "h": price, "l": price, "c": price}
            return

        if bucket == cur5["bucket"]:
            # still inside the current 5s candle — just update it
            cur5["h"] = max(cur5["h"], price)
            cur5["l"] = min(cur5["l"], price)
            cur5["c"] = price
            return

        # this tick belongs to a new 5s bucket -> the previous candle just closed
        if self._confirm_candle_matches(cur5, c["side"], c["ref"]):
            self._confirming.pop(st.token, None)
            color = "GREEN" if c["side"] == "UP" else "RED"
            log.info(
                f"[{self.name}] {st.sym} {c['side']} confirmed — {color} "
                f"{_CONFIRM_CANDLE_SEC}s candle o={cur5['o']:.2f} h={cur5['h']:.2f} "
                f"l={cur5['l']:.2f} c={cur5['c']:.2f} cleared ref {c['ref']:.2f}"
            )
            self._arm_entry(c["st"], c["side"], cur5["c"], c["stock_atr"], ts, c["meta"])
            return

        # candle closed the wrong color / didn't clear ref — open the next one
        c["cur5"] = {"bucket": bucket, "o": price, "h": price, "l": price, "c": price}

    @staticmethod
    def _confirm_candle_matches(c5: dict, side: str, ref: float) -> bool:
        """
        A _CONFIRM_CANDLE_SEC-second candle confirms the signal only when it
        is BOTH the signal's own color (green close>open for UP, red
        close<open for DOWN — a flat close matches neither) AND its close
        has cleared `ref` in the signal's direction.
        """
        if side == "UP":
            return c5["c"] > c5["o"] and c5["c"] >= ref
        return c5["c"] < c5["o"] and c5["c"] <= ref

    def _confirm_expire(self, tok: int, ts: datetime):
        c = self._confirming.pop(tok, None)
        if c is None:
            return
        log.info(
            f"[{self.name}] {c['st'].sym} {c['side']} confirmation timed out "
            f"({_CONFIRM_TIMEOUT_S}s) — signal dropped, no entry"
        )
        self._log_signal(ts, c["st"].sym, "CONFIRM_TIMEOUT", c["side"],
                         block="no_confirmation", ref=c["ref"])

    def _arm_entry(self, st: _StockState, side: str, spot: float,
                   stock_atr: float, ts: datetime, meta: dict):
        sym      = st.sym
        opt_type = "CE" if side == "UP" else "PE"
        step     = self._store.strike_step(sym)
        atm      = self._store.atm_strike(sym, spot)
        if atm is None:
            return

        # Offset is applied in the OTM direction for whichever leg we buy.
        off    = CFG["atm_offset_steps"] * step
        strike = atm + off if opt_type == "CE" else atm - off

        tok, opt_symbol, lot = self._store.get_option(sym, strike, opt_type)
        if not tok:
            self._log_signal(ts, sym, "NO_CONTRACT", side, block=f"strike={strike}")
            return
        if tok in self._positions or tok in self._pending:
            return

        qty = lot * CFG["lots"]

        # Expected option ATR from the stock ATR via ATM delta. Used by the
        # feasibility check — an option's own ATR is unknown until we have
        # watched it, and we need this decision BEFORE subscribing.
        opt_atr = stock_atr * CFG["atm_delta"]

        self._pending[tok] = {
            "sym": sym, "side": side, "opt_type": opt_type, "strike": strike,
            "opt_symbol": opt_symbol, "lot": lot, "qty": qty,
            "opt_atr": opt_atr, "stock_atr": stock_atr, "spot": spot,
            "ts": ts, "meta": meta,
        }
        self.subscribe_option(tok)
        self._hub.set_token_owner(tok, self.name)

        log.info(
            f"[{self.name}] {sym} {side} surge @ {spot:.2f} "
            f"(vol x{meta.get('vol_ratio', 0):.1f}, ROC {meta.get('roc', 0):+.2f}%) "
            f"→ arming {opt_symbol} qty={qty}, awaiting first tick"
        )

    # ══════════════════════════════════════════════════════════════════════════
    # ENTRY — stage 2: liquidity + feasibility on the leg's first real tick
    # ══════════════════════════════════════════════════════════════════════════

    def _try_fill_pending(self, tok: int, ltp: float, ts: datetime):
        p   = self._pending[tok]
        sym = p["sym"]
        qty = p["qty"]
        lot = p["lot"]

        bid, ask, bid_qty, ask_qty = self._hub.best_bid_ask(tok)
        volume = self._hub.last_volume(tok)
        oi     = self._hub.last_oi(tok)
        spread = effective_spread(ltp, bid, ask)
        rt_pts = stock_round_trip_cost_pts(ltp, qty, bid, ask)

        # ── liquidity gates ──────────────────────────────────────────────────
        block = None
        if not (CFG["prem_min"] <= ltp <= CFG["prem_max"]):
            block = f"premium={ltp:.2f}"
        elif spread > max(CFG["max_spread_pct"] * ltp, CFG["max_spread_abs"]):
            block = f"spread={spread:.2f}"
        # TEST: ask-quantity/depth gate disabled for the 1-day experiment.
        elif volume and volume < CFG["min_opt_volume_lots"] * lot:
            block = f"opt_volume={volume}"
        elif oi and oi < CFG["min_oi"]:
            block = f"oi={oi}"

        # TEST: feasibility gate disabled for the 1-day experiment.

        # Target movement is informational only during this 1-day test.
        target_pts = CFG["target_rs_min"] / qty + rt_pts

        # ── SL sizing and the cost-ratio guard ───────────────────────────────
        # FIX: the old code did `sl_pts = max(sl_pts, min_sl_pts)` with a 2.0
        # floor, which SILENTLY BROKE the rupee risk cap on every large-lot
        # stock. SBIN at qty=1500: max_loss_rs/qty = 0.80pts, the floor forced
        # 2.00pts, and actual risk became Rs 3,000 against a stated cap of
        # Rs 1,200 — 2.5x the intended size, on the biggest lots in the book.
        #
        # The money cap is now absolute. If the room it allows is too tight to
        # survive the round-trip cost, the TRADE IS REJECTED rather than the
        # stop being widened past the cap.
        # TEST (entry-quality isolation): ATR term dropped — SL is now purely
        # the flat money cap, uniform in rupees across every stock in the
        # universe regardless of that stock's option volatility.
        sl_pts   = CFG["max_loss_rs"] / qty
        required = max(CFG["min_sl_pts"], CFG["min_sl_to_cost_ratio"] * rt_pts)
        if block is None and sl_pts < required:
            block = (
                f"sl={sl_pts:.2f}pts (Rs{sl_pts * qty:.0f}) < required {required:.2f}pts "
                f"[{CFG['min_sl_to_cost_ratio']}x cost {rt_pts:.2f}] — rejected, not widened"
            )

        bracket = None
        if block is None and CFG["exit_mode"] == "spot":
            st_tok = self._by_sym[sym].token
            spot   = self.get_price(st_tok) or p["spot"]
            atr5   = self._gate.atr5(sym)
            if not atr5:
                block = "no_atr5"
            else:
                bracket = spot_bracket(p["side"], spot, atr5, CFG["spot_exit"])
                bracket["spot_token"] = st_tok
                sl_pts = CFG["spot_exit"]["backstop_rs"] / qty

        if block:
            log.info(f"[{self.name}] {sym} {p['opt_symbol']} entry BLOCKED — {block}")
            self._log_signal(ts, sym, "ENTRY_BLOCK", p["side"], block=block,
                             ltp=ltp, spread=spread, oi=oi, opt_volume=volume,
                             rt_cost=rt_pts)
            self._drop_pending(tok)
            return

        # ── place ────────────────────────────────────────────────────────────
        res = self._place_buy(p["opt_symbol"], tok, qty, ltp)
        if res is None:
            log.error(f"[{self.name}] {p['opt_symbol']} BUY failed")
            self._drop_pending(tok)
            return
        order_id, raw_fill = res

        # OrderRouter._paper_fill() returns the raw LTP for both legs — no
        # spread at all. Model the crossing here so paper P&L is comparable
        # to a live curve. (Same fix as FIX B in the candle-breakout files,
        # but with the stock spread model.)
        fill = round(raw_fill + spread / 2.0, 2) if not LIVE_MODE else raw_fill

        tr = {
            "token": tok, "sym": sym, "opt_symbol": p["opt_symbol"],
            "side": p["side"], "opt_type": p["opt_type"], "strike": p["strike"],
            "qty": qty, "lot": lot, "entry": fill, "entry_ts": ts,
            "order_id": order_id, "sl": round(fill - sl_pts, 2),
            "sl_pts": sl_pts, "rt_pts": rt_pts, "spread": spread,
            "peak": fill, "trail_armed": False, "protected": False,
            "locked_rs": None,
            "opt_atr": p["opt_atr"],
            # ATR-based trail distance, fixed at entry. FIX: the old trail was
            # a flat Rs 700 converted to points at runtime, which made the
            # distance a function of LOT SIZE rather than volatility —
            # 1.40pts on RELIANCE (lot 500) but 0.47pts on SBIN (lot 1500),
            # the latter being inside a normal spread. Now it scales with the
            # contract's own expected movement, with a floor of 2x spread so
            # it can never sit inside the quote.
            "trail_pts": max(
                CFG["trail_atr_mult"] * p["opt_atr"],
                CFG["min_trail_pts"],
                2.0 * spread,
            ),
            "entry_oi": oi, "entry_volume": volume,
        }
        if bracket:
            tr.update(bracket)
        self._positions[tok] = tr
        self._pending.pop(tok, None)
        self._trades_today += 1
        self._by_sym[sym].trades_today += 1

        log.info(
            f"[{self.name}] ENTRY {p['opt_symbol']} @ {fill:.2f} qty={qty} "
            f"SL={tr['sl']:.2f} ({sl_pts:.2f}pts / Rs{sl_pts * qty:.0f}) "
            f"target Rs{CFG['target_rs_min']:.0f} = {target_pts:.2f}pts | "
            f"cost={rt_pts:.2f}pts spread={spread:.2f} | "
            f"open={len(self._positions)}/{CFG['max_open_positions']}"
        )
        if bracket:
            log.info(
                f"[{self.name}] {p['opt_symbol']} spot bracket: entry {bracket['entry_spot']:.2f} "
                f"SL {bracket['sl_spot']:.2f} TP {bracket['tp_spot']:.2f} (atr5 {bracket['atr5']:.2f})"
            )
        self._log_trade(ts, tr, "ENTRY", fill, "OPEN", 0.0, 0.0, "")

    def _drop_pending(self, tok: int):
        self._pending.pop(tok, None)
        self._hub.clear_token_owner(tok, self.name)
        self.unsubscribe_option(tok)

    # ══════════════════════════════════════════════════════════════════════════
    # POSITION MANAGEMENT
    # ══════════════════════════════════════════════════════════════════════════

    def _manage_position(self, tok: int, ltp: float, ts: datetime):
        """
        Exit ladder. Called from option ticks AND from the heartbeat sweep.

        ORDER MATTERS — this is the bug that was fixed here originally. The
        old version checked the Rs 500 base target LAST but the Rs 900
        trail-arm BEFORE it, in a chain of early returns. A trade climbing
        normally (400 → 500 → 600 → 900) hit the Rs 500 exit at step 5 and
        was closed long before it could ever reach step 3. So the runner
        mechanism the design describes was effectively dead: every winner
        was a Rs 500 winner, and the Rs 5,000 cap was unreachable. The floor
        is still always checked BEFORE it's raised, for the same reason.

        2026-09-15: the two-stage lock (protect at target_rs_min, arm an ATR
        trail at trail_arm_rs) was replaced with a ratcheting Rs-300
        profit-lock ladder — see CFG comments. Every rung reached raises the
        floor to the PREVIOUS rung's value and never re-applies a lower one:

            >= target_rs_max (5000)  -> hard exit
            price <= floor           -> exit (SL_HIT, or TRAIL_LOCK_HIT once
                                         a rung has been locked)
            every target_rs_min (300) of unrealised profit -> floor rises to
                                         the previous rung (first rung locks
                                         protect_lock_rs)

        2026-09-16: removed the old below-300 first rung (used to lock
        protect_lock_rs=250 as soon as unreal crossed 300). No rung locks
        below target_rs_min (300) any more: first rung now needs
        first_lock_trigger_rs (400) and locks protect_lock_rs (300); second
        rung (unreal >= 600) locks second_lock_rs (400); third rung on
        (unreal >= 900) is unchanged — locks the previous rung's trigger,
        stepping by target_rs_min (300).
        """
        tr  = self._positions[tok]
        qty = tr["qty"]

        pts   = self.get_price_ts(tok)
        stale = bool(pts and (ts - pts).total_seconds() > CFG["stale_price_sec"])

        exit_px = round(max(0.05, ltp - tr["spread"] / 2.0), 2)
        unreal  = (exit_px - tr["entry"]) * qty - fixed_costs_rs(qty, tr["entry"], exit_px)

        if "sl_spot" in tr:
            age = (ts - tr["entry_ts"]).total_seconds() / 60.0
            why = spot_exit_reason(tr, self.get_price(tr["spot_token"]), unreal, age, CFG["spot_exit"])
            if why:
                self._exit(tok, why, ts, ltp)
            return

        # ── 1. hard cap ──────────────────────────────────────────────────────
        if unreal >= CFG["target_rs_max"]:
            self._exit(tok, "MAX_TARGET", ts, ltp)
            return

        # ── 2. floor — evaluated even on a stale print ───────────────────────
        # A leg that has stopped trading is exactly when the stop matters
        # most. Skipping this on staleness is what left positions unstopped.
        if ltp <= tr["sl"]:
            self._exit(tok, "TRAIL_LOCK_HIT" if tr["locked_rs"] else "SL_HIT", ts, ltp)
            return

        # Everything below is a PROFIT decision, and those should not be made
        # on an old print — a stale high would ratchet the floor to a level
        # the market has already left.
        if stale:
            return

        if ltp > tr["peak"]:
            tr["peak"] = ltp

        # ── 3. ratcheting profit-lock ladder ──────────────────────────────────
        # 2026-09-16: no rung locks below target_rs_min (300) any more.
        # First rung needs first_lock_trigger_rs (400) of unrealised profit
        # and locks protect_lock_rs (300, not 250); second rung
        # (unreal >= 600) locks second_lock_rs (400). From the third rung on
        # (unreal >= 900) it's unchanged: every further target_rs_min (300)
        # raises the floor to the PREVIOUS rung's trigger value. Floor only
        # moves up, never re-applies a lower rung — same conservative
        # check-before-raise order as step 2 above.
        step   = CFG["target_rs_min"]
        rung   = int(unreal // step)
        locked = None
        if rung == 1:
            if unreal >= CFG["first_lock_trigger_rs"]:
                locked = CFG["protect_lock_rs"]
        elif rung == 2:
            locked = CFG["second_lock_rs"]
        elif rung >= 3:
            locked = step * (rung - 1)
        if locked is not None and (tr["locked_rs"] is None or locked > tr["locked_rs"]):
            new_sl = round(tr["entry"] + locked / qty, 2)
            if new_sl > tr["sl"]:
                tr["sl"] = new_sl
            tr["locked_rs"] = locked
            log.info(
                f"[{self.name}] {tr['opt_symbol']} LOCK Rs{locked:.0f} at "
                f"unreal Rs{unreal:.0f} — stop raised to {tr['sl']:.2f}"
            )

    def _exit(self, tok: int, reason: str, ts: datetime, ltp: float = None):
        tr = self._positions.get(tok)
        if tr is None:
            return
        qty = tr["qty"]

        # FIX: the old fallback was `self.get_price(tok) or tr["entry"]`.
        # When a leg had gone silent the exit was booked AT THE ENTRY PRICE
        # and logged as a Rs 0 breakeven — corrupting the P&L record on
        # precisely the trades most likely to be losers. The last real print
        # is now used, and the row is flagged so these can be excluded from
        # any expectancy calculation.
        stale_exit = 0
        if ltp is None:
            ltp  = self.get_price(tok)
            pts  = self.get_price_ts(tok)
            if pts and (ts - pts).total_seconds() > CFG["stale_price_sec"]:
                stale_exit = 1
                log.warning(
                    f"[{self.name}] {tr['opt_symbol']} exiting on a STALE price "
                    f"({(ts - pts).total_seconds():.0f}s old) — P&L unreliable"
                )
            if ltp is None:
                ltp = tr["entry"]
                stale_exit = 1
                log.error(
                    f"[{self.name}] {tr['opt_symbol']} NO price available at exit — "
                    f"booking at entry. This row is not real P&L."
                )

        res = self._place_sell_with_retry(tr["opt_symbol"], tok, qty, ltp)
        if res is None:
            log.error(
                f"[{self.name}] EXIT FAILED {tr['opt_symbol']} — "
                f"position may still be open. MANUAL CHECK REQUIRED."
            )
            return
        _, raw_exit = res

        exit_px = round(max(0.05, raw_exit - tr["spread"] / 2.0), 2) if not LIVE_MODE else raw_exit
        gross   = (exit_px - tr["entry"]) * qty
        net     = net_pnl_rs(tr["entry"], exit_px, qty)

        self._today_pnl += net
        tis = (ts - tr["entry_ts"]).total_seconds()

        tr.update({
            "exit_price": exit_px, "exit_reason": reason,
            "pnl": net, "gross_pnl": gross, "time_in_trade_s": tis,
            "stale_exit": stale_exit,
        })
        self._completed.append(tr)
        self._positions.pop(tok, None)

        # Release the token — the refcount leak that FIX D fixed elsewhere.
        self._hub.clear_token_owner(tok, self.name)
        self.unsubscribe_option(tok)

        log.info(
            f"[{self.name}] EXIT [{reason}] {tr['opt_symbol']} "
            f"{tr['entry']:.2f} → {exit_px:.2f} | gross={gross:.0f} net={net:.0f} "
            f"| {tis / 60:.1f}min | day={self._today_pnl:.0f} "
            f"| open={len(self._positions)}"
        )
        self._log_trade(ts, tr, "EXIT", exit_px, "CLOSED", net, gross, reason)

    # ══════════════════════════════════════════════════════════════════════════
    # LOGGING
    # ══════════════════════════════════════════════════════════════════════════

    _TRADE_FIELDS = [
        "timestamp", "stock", "symbol", "action", "side", "opt_type", "strike",
        "price", "qty", "lot", "sl", "sl_pts", "status", "pnl", "gross_pnl",
        "cost_drag", "rt_cost_pts", "spread", "reason", "mode", "order_id",
        "time_in_trade_s", "entry_oi", "entry_volume", "opt_atr", "peak",
        "trail_pts", "protected", "trail_armed", "stale_exit",
    ] + VIX_FIELDS + VIX_TRADE_FIELDS

    _SIGNAL_FIELDS = [
        "timestamp", "stock", "event", "side", "block_reason",
        "close", "vol_ratio", "roc", "vwap",
        "ltp", "spread", "oi", "opt_volume", "rt_cost",
    ] + VIX_FIELDS

    def _vix_block(self):
        """None if the VIX gate is off or passes, else a block reason.
        Missing VIX data blocks (no evidence of a rise = no trade)."""
        if self.VIX_GATE_PCT is None:
            return None
        chg = self._vix.chg_open_now()
        if chg is None:
            return "vix_unavailable"
        if chg < self.VIX_GATE_PCT:
            return f"vix_chg_open={chg}% < {self.VIX_GATE_PCT}%"
        return None

    def _log_trade(self, ts, tr, action, price, status, pnl, gross, reason):
        row = {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "stock": tr["sym"], "symbol": tr["opt_symbol"], "action": action,
            "side": tr["side"], "opt_type": tr["opt_type"], "strike": tr["strike"],
            "price": round(price, 2), "qty": tr["qty"], "lot": tr["lot"],
            "sl": tr["sl"], "sl_pts": round(tr["sl_pts"], 2),
            "status": status, "pnl": round(pnl, 2), "gross_pnl": round(gross, 2),
            "cost_drag": round(gross - pnl, 2), "rt_cost_pts": tr["rt_pts"],
            "spread": tr["spread"], "reason": reason,
            "mode": "LIVE" if LIVE_MODE else "PAPER", "order_id": tr["order_id"],
            "time_in_trade_s": round(tr.get("time_in_trade_s", 0)),
            "entry_oi": tr.get("entry_oi", ""), "entry_volume": tr.get("entry_volume", ""),
            "opt_atr": round(tr.get("opt_atr", 0), 2), "peak": round(tr.get("peak", 0), 2),
            "trail_pts": round(tr.get("trail_pts", 0), 2),
            "protected": int(tr.get("protected", False)),
            "trail_armed": int(tr.get("trail_armed", False)),
            "stale_exit": tr.get("stale_exit", 0),
        }
        row.update(self._vix.fields(ts))
        if action == "ENTRY":
            tr["vix_entry"] = row.get("vix", "")
        row["vix_entry"] = tr.get("vix_entry", "")
        if action != "ENTRY" and row["vix_entry"] and row.get("vix"):
            row["vix_chg_trade_pct"] = round((row["vix"] / row["vix_entry"] - 1) * 100, 3)
        self._write_csv(self.CSV_FILE, self._TRADE_FIELDS, row)

    def _log_signal(self, ts, sym, event, side, block="", **kw):
        row = {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "stock": sym, "event": event, "side": side, "block_reason": block,
        }
        row.update(self._vix.fields(ts))
        for k, v in kw.items():
            row[k] = round(v, 4) if isinstance(v, float) else v
        self._write_csv(
            self.CSV_FILE.replace("_trades.csv", "_signals.csv"),
            self._SIGNAL_FIELDS, row,
        )

    @staticmethod
    def _write_csv(fname, fields, row):
        try:
            # append_row rewrites the header once if columns were added (VIX)
            append_row(fname, fields, row)
        except Exception as e:
            log.error(f"[STOCK_OPT_SCANNER] CSV write failed ({fname}): {e}")

    # ══════════════════════════════════════════════════════════════════════════
    # EOD
    # ══════════════════════════════════════════════════════════════════════════

    def eod_summary(self):
        log.info(f"\n[{self.name}] {'=' * 50}")
        log.info(f"[{self.name}] END OF DAY | mode={'LIVE' if LIVE_MODE else 'PAPER'}")
        log.info(f"[{self.name}] Trades taken   : {self._trades_today}")
        log.info(f"[{self.name}] VIX            : {self._vix.summary()}")

        if self._positions:
            log.error(
                f"[{self.name}] {len(self._positions)} POSITION(S) STILL OPEN "
                f"at EOD summary: {[t['opt_symbol'] for t in self._positions.values()]}"
            )

        wins   = [t for t in self._completed if t["pnl"] > 0]
        losses = [t for t in self._completed if t["pnl"] <= 0]
        gross  = sum(t.get("gross_pnl", 0) for t in self._completed)

        for t in self._completed:
            log.info(
                f"[{self.name}]   {t['sym']:<12} {t['opt_symbol']} [{t['exit_reason']}] "
                f"entry={t['entry']:.2f} exit={t['exit_price']:.2f} "
                f"gross={t.get('gross_pnl', 0):.0f} net={t['pnl']:.0f} "
                f"({t['time_in_trade_s'] / 60:.1f}min)"
            )

        by_reason = {}
        for t in self._completed:
            by_reason.setdefault(t["exit_reason"], []).append(t["pnl"])
        for r, v in sorted(by_reason.items()):
            log.info(f"[{self.name}]   {r:<12} n={len(v):<3} sum={sum(v):.0f} avg={statistics.mean(v):.0f}")

        if self._completed:
            wr = len(wins) / len(self._completed) * 100
            log.info(f"[{self.name}] W/L            : {len(wins)}/{len(losses)}  (win rate {wr:.1f}%)")
        log.info(f"[{self.name}] Gross PnL      : {gross:.0f}")
        log.info(f"[{self.name}] Cost drag      : {gross - self._today_pnl:.0f}")
        log.info(f"[{self.name}] NET PnL        : {self._today_pnl:.0f}")
        log.info(f"[{self.name}] {'=' * 50}\n")

