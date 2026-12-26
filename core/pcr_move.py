"""
core/pcr_move.py

PCR level and movement at one moment, for logging on trades. LOGGING ONLY.

Source: the tick recorder's data/ticks/<date>/snapshot_1m.csv, one row a minute
(<index>_pcr_oi_all). Same data and definitions as the 2026-12-26 test in
/home/trader/backtest_data/bb_stoch_dec2026/pcr.py:

  pcr            level now
  pcr_chg_day    now minus the 09:25 value (earlier readings use stale OI)
  pcr_chg_30m    now minus 30 minutes ago (not before 09:20)
  pcr_move       RISING | FALLING | FLAT, from pcr_chg_day
  pcr_supports   1 if the move backs the trade (rising+CE, falling+PE),
                 0 if it opposes it, blank if flat or unknown
"""

import csv
import logging
import os
from datetime import datetime, timedelta

log = logging.getLogger("core.pcr_move")

PCR_FIELDS = ["pcr", "pcr_chg_day", "pcr_chg_30m", "pcr_move", "pcr_supports"]
_TICKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ticks")
_MAX_AGE_MIN = 5


def pcr_fields(index: str, opt_type: str, ts: datetime, base: str = _TICKS) -> dict:
    """index: 'nifty' | 'banknifty'. Never raises; unknown values are blank."""
    out = dict.fromkeys(PCR_FIELDS, "")
    try:
        vals = {}
        with open(os.path.join(base, ts.strftime("%Y-%m-%d"), "snapshot_1m.csv"), newline="") as f:
            for r in csv.DictReader(f):
                v = r.get(f"{index}_pcr_oi_all")
                if v:
                    vals[r["ts"][11:16]] = float(v)

        def at(hm):                       # last value at or before hh:mm
            k = [x for x in vals if x <= hm]
            return (max(k), vals[max(k)]) if k else (None, None)

        now_hm = ts.strftime("%H:%M")
        hm, now = at(now_hm)
        if hm is None or hm < (ts - timedelta(minutes=_MAX_AGE_MIN)).strftime("%H:%M"):
            return out
        out["pcr"] = now
        ago = at(max("09:20", (ts - timedelta(minutes=30)).strftime("%H:%M")))[1]
        if ago is not None:
            out["pcr_chg_30m"] = round(now - ago, 3)
        ref = at("09:25")[1]
        if ref is not None and now_hm > "09:25":
            chg = round(now - ref, 3)
            out["pcr_chg_day"] = chg
            out["pcr_move"] = "RISING" if chg > 0 else "FALLING" if chg < 0 else "FLAT"
            if chg:
                out["pcr_supports"] = int((chg > 0) == (opt_type == "CE"))
    except Exception as e:
        log.warning(f"PCR movement unavailable: {e}")
    return out
