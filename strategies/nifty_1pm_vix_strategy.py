"""
strategies/nifty_1pm_vix_strategy.py

NIFTY_1PM_VIX — one Nifty ATM option buy a day at 13:00. PAPER ONLY.

RULES
─────
  13:00   VIX now  >  yesterday's VIX close ?   no / equal -> no trade today
          Nifty    >  today's 09:15 open        -> BUY ATM CE
          Nifty    <  today's 09:15 open        -> BUY ATM PE
          Nearest expiry (expiry day included), 1 lot. One decision, one trade.
  Stop    net P&L (after charges) <= -Rs1500, checked ONCE A MINUTE, because
          that is how it was backtested. The loss can therefore exceed 1500.
          The first moment an every-tick stop would have fired is logged in
          tick_stop_time / tick_stop_net for comparison.
  Exit    15:10. No target, no trailing.

BACKTEST (2026-12-26, /home/trader/backtest_data/one_trade_dec2026/)
  2 years, model option prices : 266 trades, +Rs521/trade, 45% wins, max DD 16.9k
  Recorded bid/ask, 54 days    :  30 trades, +Rs1107/trade
  Not statistically proven: chosen from a large search; a few big days make
  most of the profit.

FILLS
  Buy at the ask, sell at the bid (hub depth). If depth is missing, last price
  +/- half the modelled spread. Charges = core.costs.fixed_costs_rs.

FILES
  nifty_1pm_vix_trades.csv   closed trades
  nifty_1pm_vix_days.csv     one row per day, skipped days too, with VIX and PCR

RESTARTS
  The open is recovered from the hub backfill. A day already in the days CSV is
  never decided again. A trade open at the time of a restart is NOT resumed.
"""

import csv
import logging
import os
from datetime import datetime, time as dtime, timedelta

from core.base_strategy import BaseStrategy
from core.costs import entry_fill, exit_fill, net_pnl_rs
from core.csv_log import append_row
from core.instruments import get_atm_strike

VIX_TOKEN = 264969
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CFG = {
    "open_time"         : dtime(9, 15),
    "open_latest"       : dtime(9, 16),   # first tick later than this is not the open
    "decision_time"     : dtime(13, 0),
    "decision_deadline" : dtime(13, 5),   # data or fill still missing by then -> no trade
    "exit_time"         : dtime(15, 10),
    "exit_deadline"     : dtime(15, 11),  # no fresh quote by then -> exit on the last price
    "stop_rs"           : 1500.0,
    "lots"              : 1,
    "strike_step"       : 50,
    "max_price_age_sec" : 5,
    "max_vix_age_sec"   : 120,
}


class Nifty1pmVixStrategy(BaseStrategy):

    INDEX_TOKEN = 256265
    LIVE_MODE   = False          # paper only: pre_market() refuses to run if changed
    TRADES_CSV  = "nifty_1pm_vix_trades.csv"
    DAYS_CSV    = "nifty_1pm_vix_days.csv"

    TRADE_FIELDS = [
        "date", "side", "symbol", "strike", "expiry", "qty",
        "entry_time", "entry_spot", "entry_premium",
        "exit_time", "exit_spot", "exit_premium", "exit_reason",
        "gross_pnl", "costs", "net_pnl", "best_net", "worst_net",
        "tick_stop_time", "tick_stop_net",
        "vix_prev_close", "vix_entry", "vix_exit", "pcr_entry", "mode", "order_id",
    ]
    DAY_FIELDS = [
        "date", "time", "decision", "reason", "side",
        "nifty_open", "nifty_now", "nifty_chg_pct",
        "vix_prev_close", "vix_prev_date", "vix_now", "vix_chg_pct", "pcr",
    ]

    def __init__(self, market_hub):
        super().__init__(market_hub)
        self.log          = logging.getLogger("strategy.nifty_1pm_vix")
        self._enabled     = False
        self._pm          = None
        self._instruments = None
        self._expiry      = None
        self._open        = None
        self._vix_prev    = None
        self._vix_date    = ""
        self._decided     = False
        self._pending     = None
        self._trade       = None
        self._net_today   = 0.0
        self._summary     = "no decision made"

    @property
    def name(self) -> str:
        return "NIFTY_1PM_VIX"

    # ── Pre-market ────────────────────────────────────────────────────────────

    def pre_market(self, pm, instruments) -> bool:
        if self.LIVE_MODE:
            self.log.error(f"[{self.name}] paper-only strategy, LIVE_MODE must stay False — not running")
            return False
        self._pm, self._instruments, self._expiry = pm, instruments, pm.expiry_date
        if self._expiry is None:
            self.log.error(f"[{self.name}] no expiry from pre-market — skipping today")
            return False
        today = self._now().date()
        self._decided = self._already_decided(today)
        if self._decided:
            self._summary = "already decided before this restart"
            self.log.warning(f"[{self.name}] today is already in {self.DAYS_CSV} — no new trade; "
                             f"a trade open before the restart is not resumed")
        self._load_prev_vix(today)
        self._hub.subscribe_passive([VIX_TOKEN])
        self._enabled = True
        self.log.info(f"[{self.name}] Pre-market [PAPER] | expiry={self._expiry} "
                      f"VIX prev close={self._vix_prev} ({self._vix_date})")
        return True

    @staticmethod
    def _now() -> datetime:
        from core.market_hub import _now_ist
        return _now_ist()

    def _already_decided(self, today) -> bool:
        if not os.path.isfile(self.DAYS_CSV):
            return False
        with open(self.DAYS_CSV, newline="") as f:
            return any(r.get("date") == today.isoformat() for r in csv.DictReader(f))

    def _load_prev_vix(self, today):
        """Last daily VIX close before today: Kite daily candles, else the tick recorder."""
        try:
            rows = self._hub.kite.historical_data(
                VIX_TOKEN, today - timedelta(days=12), today - timedelta(days=1), "day")
            rows = [r for r in rows if r["date"].date() < today and r["close"]]
            if rows:
                self._vix_prev = float(rows[-1]["close"])
                self._vix_date = rows[-1]["date"].date().isoformat()
                return
        except Exception as e:
            self.log.warning(f"[{self.name}] VIX history fetch failed: {e}")
        base = os.path.join(_ROOT, "data", "ticks")
        try:
            for d in sorted((x for x in os.listdir(base) if x < today.isoformat()), reverse=True)[:5]:
                p = os.path.join(base, d, "snapshot_1m.csv")
                if not os.path.isfile(p):
                    continue
                with open(p, newline="") as f:
                    v = [r["vix"] for r in csv.DictReader(f) if r.get("vix")]
                if v:
                    self._vix_prev, self._vix_date = float(v[-1]), d
                    self.log.warning(f"[{self.name}] VIX prev close taken from recorder {d}")
                    return
        except Exception as e:
            self.log.warning(f"[{self.name}] VIX recorder fallback failed: {e}")
        self.log.error(f"[{self.name}] no previous VIX close — today will be skipped")

    # ── Data in ───────────────────────────────────────────────────────────────

    def on_candle(self, candle: dict, ts: datetime):
        # Only the pre-open backfill reaches here (Nifty has no live hub candles).
        if self._open is None and candle["ts"].time() == CFG["open_time"]:
            self._open = float(candle["open"])
            self.log.info(f"[{self.name}] Nifty open {self._open:.2f} from backfill")

    def on_tick(self, price: float, ts: datetime, tick_ts: datetime):
        # Everything runs from Nifty ticks (~1/s). Option ticks are not used:
        # the hub sends an option owned by another strategy only to its owner.
        if not self._enabled:
            return
        t_ex = tick_ts or ts
        if t_ex.date() != ts.date():       # holiday / stale snapshot tick
            return
        if self._open is None and CFG["open_time"] <= t_ex.time() < CFG["open_latest"]:
            self._open = price
            self.log.info(f"[{self.name}] Nifty open {price:.2f}")

        if self._trade:
            self._manage(price, ts)
        elif self._pending:
            self._try_fill(ts)
        elif not self._decided and ts.time() >= CFG["decision_time"]:
            self._decide(price, ts)

    # ── 13:00 decision ────────────────────────────────────────────────────────

    def _vix_now(self, ts):
        v, vts = self.get_price(VIX_TOKEN), self.get_price_ts(VIX_TOKEN)
        if not v or vts is None or (ts - vts).total_seconds() > CFG["max_vix_age_sec"]:
            return None
        return v

    def _decide(self, spot: float, ts: datetime):
        vix  = self._vix_now(ts)
        late = ts.time() >= CFG["decision_deadline"]
        missing = [n for n, v in (("nifty_open", self._open), ("vix_prev_close", self._vix_prev),
                                  ("vix_now", vix)) if v is None]
        if late:
            why = "missing " + "+".join(missing) if missing else "no decision by 13:05 (late start or error, see log)"
            self._finish_decision("SKIP", why, "", spot, vix, ts)
        elif missing:
            return                                   # try again on the next tick
        elif vix <= self._vix_prev:
            self._finish_decision("SKIP", "VIX not above yesterday's close", "", spot, vix, ts)
        elif spot == self._open:
            self._finish_decision("SKIP", "Nifty exactly at open", "", spot, vix, ts)
        else:
            side   = "CE" if spot > self._open else "PE"
            strike = get_atm_strike(spot, step=CFG["strike_step"])
            token, sym = self._instruments.get_option_token(strike, side, self._expiry)
            lot = self._instruments.lot_size(token) if token else 0
            if not token or lot <= 0:
                self._finish_decision("SKIP", f"no contract for {strike}{side}", side, spot, vix, ts)
                return
            self._decided = True
            self.subscribe_option(token)
            self._pending = {"side": side, "strike": strike, "token": token, "sym": sym,
                             "qty": lot * CFG["lots"], "spot": spot, "vix": vix}
            self.log.info(f"[{self.name}] signal BUY {sym} | Nifty {spot:.2f} vs open {self._open:.2f} "
                          f"| VIX {vix:.2f} vs {self._vix_prev:.2f}")
            self._try_fill(ts)

    def _finish_decision(self, decision, reason, side, spot, vix, ts):
        self._decided = True
        self._summary = f"{decision} {side} ({reason})"
        pct = lambda a, b: round((a / b - 1) * 100, 3) if a and b else ""
        append_row(self.DAYS_CSV, self.DAY_FIELDS, {
            "date": ts.date().isoformat(), "time": ts.strftime("%H:%M:%S"),
            "decision": decision, "reason": reason, "side": side,
            "nifty_open": self._open or "", "nifty_now": round(spot, 2),
            "nifty_chg_pct": pct(spot, self._open),
            "vix_prev_close": self._vix_prev or "", "vix_prev_date": self._vix_date,
            "vix_now": vix or "", "vix_chg_pct": pct(vix, self._vix_prev),
            "pcr": self._pm.pcr if self._pm.pcr is not None else "",
        })
        self.log.info(f"[{self.name}] 13:00 decision: {self._summary}")

    # ── Prices and entry ──────────────────────────────────────────────────────

    def _quote(self, token, ts, side):
        """Fill price for 'buy' (ask) or 'sell' (bid); None if there is no recent tick."""
        px, pts = self.get_price(token), self.get_price_ts(token)
        if not px or pts is None or (ts - pts).total_seconds() > CFG["max_price_age_sec"]:
            return None
        bid, ask, _, _ = self._hub.best_bid_ask(token)
        if side == "buy":
            return ask or entry_fill(px)
        return bid or exit_fill(px)

    def _try_fill(self, ts: datetime):
        p  = self._pending
        px = self._quote(p["token"], ts, "buy")
        if px is None:
            if ts.time() >= CFG["decision_deadline"]:
                self._pending = None
                self.unsubscribe_option(p["token"])
                self._finish_decision("SKIP", "no option price by 13:05", p["side"], p["spot"], p["vix"], ts)
            return
        self._pending = None
        order_id, fill = self._place_buy(p["sym"], p["token"], p["qty"], px)
        self._trade = {**p, "entry": fill, "entry_ts": ts, "order_id": order_id, "pcr": self._pm.pcr,
                       "minute": ts.replace(second=0, microsecond=0),
                       "best": 0.0, "worst": 0.0, "tick_stop": None}
        self.log.info(f"[{self.name}] [PAPER] ENTRY BUY {p['sym']} x{p['qty']} @ {fill:.2f}")
        self._finish_decision("TRADE", "VIX above yesterday's close", p["side"], p["spot"], p["vix"], ts)

    # ── Exit ──────────────────────────────────────────────────────────────────

    def _manage(self, spot: float, ts: datetime):
        t   = self._trade
        due = ts.time() >= CFG["exit_time"]
        bid = self._quote(t["token"], ts, "sell")
        if bid is None:
            if ts.time() < CFG["exit_deadline"]:
                return
            bid = exit_fill(self.get_price(t["token"]) or t["entry"])
            self.log.warning(f"[{self.name}] no recent price for {t['sym']} at exit — using {bid:.2f}")
        net = net_pnl_rs(t["entry"], bid, t["qty"])
        t["best"], t["worst"] = max(t["best"], net), min(t["worst"], net)
        if t["tick_stop"] is None and net <= -CFG["stop_rs"]:
            t["tick_stop"] = (ts, net)
        minute     = ts.replace(second=0, microsecond=0)
        new_minute = minute > t["minute"]
        t["minute"] = minute
        if due:
            self._exit(bid, "TIME_1510", spot, ts)
        elif new_minute and net <= -CFG["stop_rs"]:
            self._exit(bid, "STOP", spot, ts)

    def _exit(self, bid: float, reason: str, spot: float, ts: datetime):
        t = self._trade
        _, sell = self._place_sell(t["sym"], t["token"], t["qty"], bid)
        self._trade = None
        self.unsubscribe_option(t["token"])
        gross = (sell - t["entry"]) * t["qty"]
        net   = net_pnl_rs(t["entry"], sell, t["qty"])
        self._net_today += net
        stop = t["tick_stop"]
        append_row(self.TRADES_CSV, self.TRADE_FIELDS, {
            "date": t["entry_ts"].date().isoformat(), "side": t["side"], "symbol": t["sym"],
            "strike": t["strike"], "expiry": self._expiry, "qty": t["qty"],
            "entry_time": t["entry_ts"].strftime("%H:%M:%S"), "entry_spot": round(t["spot"], 2),
            "entry_premium": round(t["entry"], 2),
            "exit_time": ts.strftime("%H:%M:%S"), "exit_spot": round(spot, 2),
            "exit_premium": round(sell, 2), "exit_reason": reason,
            "gross_pnl": round(gross, 2), "costs": round(gross - net, 2), "net_pnl": round(net, 2),
            "best_net": round(t["best"], 2), "worst_net": round(t["worst"], 2),
            "tick_stop_time": stop[0].strftime("%H:%M:%S") if stop else "",
            "tick_stop_net": round(stop[1], 2) if stop else "",
            "vix_prev_close": self._vix_prev, "vix_entry": t["vix"],
            "vix_exit": self.get_price(VIX_TOKEN) or "",
            "pcr_entry": t["pcr"] if t["pcr"] is not None else "",
            "mode": "PAPER", "order_id": t["order_id"],
        })
        self.log.info(f"[{self.name}] [PAPER] EXIT [{reason}] {t['sym']} @ {sell:.2f} "
                      f"(entry {t['entry']:.2f}) | gross={gross:.0f} net={net:.0f}")

    # ── End of day ────────────────────────────────────────────────────────────

    def eod_summary(self):
        self.log.info(f"[{self.name}] END OF DAY | {self._summary} | net={self._net_today:.0f}")
        if self._trade:
            self.log.error(f"[{self.name}] position still open at EOD: {self._trade['sym']}")
