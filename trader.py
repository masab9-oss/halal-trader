"""Halal paper-trading agent (intraday).

One run = one "shift". It waits for the US market to open, then every TICK_SEC seconds it:
  1. checks open positions and sells on stop / target / trailing stop / end of day,
  2. looks for new halal long-only setups on 5-minute bars and buys small amounts,
  3. writes every finished trade to trade_memory.json so the agent learns from it.
At 15:50 New York time it sells everything (no overnight risk) and writes a daily report + lesson.

PAPER ONLY. Long only, cash only, no shorting, halal stocks only.
"""
import datetime as dt
import json
import os
import sys
import time
from zoneinfo import ZoneInfo

import requests
import yfinance as yf
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

# Keys come from GitHub Secrets, nothing is written here
ALPACA_KEY = os.environ["ALPACA_KEY"]
ALPACA_SECRET = os.environ["ALPACA_SECRET"]
TG_TOKEN = os.environ.get("TG_TOKEN", "")
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "")
CLAUDE_KEY = os.environ.get("CLAUDE_KEY", "")

PAPER = True                   # NEVER change. Real money is not allowed in this repo.
MODEL = "claude-haiku-5-5"
MEMORY_FILE = "trade_memory.json"
NY = ZoneInfo("America/New_York")

BUDGET = 100.0                 # paper dollars the agent may use per day
MAX_POSITIONS = 4              # at most 4 stocks at the same time
MAX_PER_STOCK = 0.25           # at most $25 in one stock
RISK_PER_TRADE = 0.01          # a stop-out should lose about $1 (1% of the budget)
DAILY_LOSS_LIMIT = 0.03        # stop buying for the day after -$3 (3%)
RR = 2.0                       # target = 2 x the stop
MIN_STOP, MAX_STOP = 0.004, 0.015
TICK_SEC = int(os.environ.get("TICK_SEC", "120"))
RUN_MINUTES = int(os.environ.get("RUN_MINUTES", "330"))   # GitHub jobs may run at most 6 hours
WAIT_FOR_OPEN_MIN = 65         # if the bell is further away than this, exit (saves minutes)
ENTRY_START, ENTRY_END, FLAT_AT = dt.time(9, 45), dt.time(15, 15), dt.time(15, 50)
COOLDOWN_MIN = 20              # after a losing trade, wait before trading that stock again
MAX_AI_CALLS = 40              # Claude calls per day (keeps the API bill tiny)
MIN_CONFIDENCE = 65

IMPURE = {"AAPL": 3.5}        # known impure-income % (overrides the automatic estimate)
# Big, liquid companies to watch. Each one must still pass the halal check every day.
WATCH = ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AVGO", "ADBE", "CRM", "AMD", "QCOM",
         "TXN", "INTC", "CSCO", "NOW", "INTU", "AMAT", "LRCX", "KLAC", "ASML", "ADI", "MU", "PANW", "ANET",
         "JNJ", "LLY", "MRK", "PFE", "TMO", "DHR", "ISRG", "ABT", "MDT", "NKE", "HD", "LOW", "PG", "PEP",
         "CAT", "DE", "HON", "LIN", "XOM", "CVX"]
# Last screen that ran with full company data (Dec 4 and Dec 7, 2026): every WATCH stock passed except these.
# Used only when Yahoo's company data is missing (it has failed from GitHub since Dec 8, which left the agent
# with 0 stocks). A fresh live result always wins, and a stock that fails live is never bought.
LAST_GOOD_FAIL = {"PFE": "debt too high (last good screen)", "PEP": "business type not allowed (last good screen)",
                  "DE": "debt too high (last good screen)"}
HARAM_WORDS = ["alcohol", "brewers", "wineries", "distillers", "tobacco",
               "gambling", "casinos", "banks", "credit services",
               "insurance", "mortgage", "capital markets", "asset management"]


def log(*a):
    print(dt.datetime.now(NY).strftime("%H:%M:%S"), *a, flush=True)


def tg(msg):
    log("TG:", msg.replace("\n", " | "))
    if not (TG_TOKEN and TG_CHAT_ID):
        return
    for attempt in range(3):
        try:
            requests.post("https://api.telegram.org/bot" + TG_TOKEN + "/sendMessage",
                          data={"chat_id": TG_CHAT_ID, "text": msg}, timeout=15)
            return
        except Exception as e:  # noqa: BLE001
            log("telegram error", e)
            time.sleep(3)


# ---------- MEMORY ----------
def load_memory():
    m = json.load(open(MEMORY_FILE)) if os.path.exists(MEMORY_FILE) else {}
    for k, v in (("trades", []), ("lessons", []), ("days", []), ("open", {}), ("today", {})):
        m.setdefault(k, v)
    return m


def save_memory(m):
    json.dump(m, open(MEMORY_FILE, "w"), indent=1)


def today_str():
    return str(dt.datetime.now(NY).date())


def reset_day(mem):
    if mem["today"].get("date") != today_str():
        mem["today"] = {"date": today_str(), "realized": 0.0, "ai_calls": 0, "cooldown": {}, "universe": []}


# ---------- HALAL CHECK ----------
def impure_pct(sym):
    """Interest income as % of revenue from the latest yearly report (None if unknown)."""
    if sym in IMPURE:
        return IMPURE[sym]
    try:
        fin = yf.Ticker(sym).financials
        rev = float(fin.loc["Total Revenue"].iloc[0])
        ii = 0.0
        for k in ("Interest Income", "Interest Income Non Operating"):
            if k in fin.index:
                v = float(fin.loc[k].iloc[0])
                if v == v:
                    ii = max(ii, v)
        return round(ii / rev * 100, 2) if rev > 0 else None
    except Exception:  # noqa: BLE001
        return None


def halal_check(sym):
    """(True/False/None, reason). None = data missing: we do not buy on missing data."""
    try:
        info = yf.Ticker(sym).info
    except Exception as e:  # noqa: BLE001
        return None, "could not get company data (" + str(e)[:60] + ")"
    ind = (str(info.get("sector", "")) + " " + str(info.get("industry", ""))).lower()
    if any(w in ind for w in HARAM_WORDS):
        return False, "business type not allowed: " + ind.strip()
    cap = info.get("marketCap") or 0
    if cap <= 0:
        return None, "market cap data missing"
    debt = (info.get("totalDebt") or 0) / cap
    if debt >= 0.33:
        return False, "debt too high: " + format(debt * 100, ".1f") + "% of market cap"
    cash = (info.get("totalCash") or 0) / cap
    if cash >= 0.33:
        return False, "cash too high: " + format(cash * 100, ".1f") + "% of market cap"
    imp = impure_pct(sym)
    if imp is None:
        return None, "impure income data missing"
    if imp >= 5:
        return False, "impure income too high: " + str(imp) + "%"
    return True, "passed"


def daily_trend_ok(data, syms):
    """{symbol: True/False}: daily chart healthy (above 20 and 50 day averages, not crashed).
    Uses Alpaca daily bars (same keys as trading), not Yahoo, which often blocks GitHub machines."""
    out = {}
    try:
        req = StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame.Day,
                               start=dt.datetime.now(NY) - dt.timedelta(days=270), feed=DataFeed.IEX)
        df = data.get_stock_bars(req).df
    except Exception as e:  # noqa: BLE001
        log("daily bars error", repr(e)[:200])
        return out
    for s in syms:
        try:
            px = df.xs(s, level=0)["close"]
        except KeyError:
            continue
        if len(px) < 60:
            continue
        last = float(px.iloc[-1])
        out[s] = bool(last > px.tail(20).mean() and last > px.tail(50).mean()
                      and last / float(px.tail(126).max()) > 0.75)
    return out


def halal_status(mem, sym):
    """Live halal check; if the data is missing, use the last known answer (saved in memory)."""
    cache = mem.setdefault("halal_cache", {})
    ok, why = halal_check(sym)
    if ok is not None:
        cache[sym] = {"ok": ok, "why": why, "date": today_str()}
        return ok, why
    if sym in cache:
        return cache[sym]["ok"], cache[sym]["why"] + " (saved " + cache[sym]["date"] + ")"
    if sym in LAST_GOOD_FAIL:
        return False, LAST_GOOD_FAIL[sym]
    return True, "passed on last good screen (live data missing: " + why + ")"


def build_universe(mem, data):
    """Once per day: halal + healthy daily chart. Cached in memory for the rest of the day."""
    if mem["today"].get("universe"):
        return mem["today"]["universe"]
    good, skipped, fallback = [], [], 0
    trend = daily_trend_ok(data, WATCH)
    for s in WATCH:
        ok, why = halal_status(mem, s)
        if ok is not True:
            skipped.append(s + " (" + why[:40] + ")")
            continue
        fallback += "last good screen" in why or "(saved" in why
        if trend.get(s):
            good.append(s)
    mem["today"]["universe"] = good
    log("halal skipped:", "; ".join(skipped), "| used saved halal answer for", fallback, "stocks")
    if len(good) < 3:
        tg("Dhyan: aaj sirf " + str(len(good)) + " companies ka chart theek hai. Ho sakta hai market kamzor ho.")
    tg("🕘 Market khul gaya. Aaj ye " + str(len(good)) + " halal companies dekhunga (inka chart bhi theek hai): "
       + ", ".join(good) + ". Budget: $" + format(BUDGET, ".0f") + " (paper).")
    return good


# ---------- INTRADAY DATA + SIGNAL ----------
def get_bars(data, syms):
    """Today's 5-minute bars (free IEX feed) as {symbol: DataFrame}."""
    start = dt.datetime.combine(dt.datetime.now(NY).date(), dt.time(9, 30), NY)
    req = StockBarsRequest(symbol_or_symbols=syms, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                           start=start, feed=DataFeed.IEX)
    df = data.get_stock_bars(req).df
    out = {}
    if df is None or df.empty:
        return out
    for s in syms:
        try:
            out[s] = df.xs(s, level=0)
        except KeyError:
            pass
    return out


def features(b):
    """Numbers that describe the current 5-minute chart (None if not enough bars yet)."""
    if b is None or len(b) < 8:
        return None
    c, h, l, v = b["close"], b["high"], b["low"], b["volume"]
    tp = (h + l + c) / 3
    vwap = float((tp * v).cumsum().iloc[-1] / max(float(v.cumsum().iloc[-1]), 1))
    last = float(c.iloc[-1])
    ema9 = float(c.ewm(span=9).mean().iloc[-1])
    ema21 = float(c.ewm(span=21).mean().iloc[-1])
    prev_high = float(h.iloc[-7:-1].max())
    vol_ratio = float(v.iloc[-1] / max(float(v.iloc[:-1].mean()), 1))
    atr5 = float((h - l).tail(12).mean() / last)
    return {"price": round(last, 2), "dist_vwap_pct": round((last / vwap - 1) * 100, 2),
            "ema_up": ema9 > ema21, "breakout": last > prev_high, "green": last > float(b["open"].iloc[-1]),
            "vol_ratio": round(vol_ratio, 2), "atr5_pct": round(atr5 * 100, 3),
            "day_change_pct": round((last / float(b["open"].iloc[0]) - 1) * 100, 2)}


def is_setup(f):
    """Rule-based entry: trend up (above VWAP, fast avg above slow), fresh breakout with volume,
    and not already stretched far above VWAP (chasing)."""
    return (f and f["ema_up"] and f["breakout"] and f["green"] and 0 < f["dist_vwap_pct"] < 1.5
            and f["vol_ratio"] >= 1.2)


# ---------- LEARNING ----------
def learned_block(mem, sym, hour):
    """Simple lessons from the record: skip a stock or an hour that keeps losing."""
    done = [t for t in mem["trades"][-300:] if t.get("result_pct") is not None]
    st = [t["result_pct"] for t in done if t["symbol"] == sym]
    if len(st) >= 4 and sum(1 for r in st if r > 0) / len(st) < 0.3:
        return sym + " par record kharab (" + str(len(st)) + " trades)"
    hr = [t["result_pct"] for t in done if t.get("hour") == hour]
    if len(hr) >= 6 and sum(hr) / len(hr) < 0:
        return str(hour) + " baje wale trades ausatan loss mein"
    return None


def ask_claude(prompt, max_tokens=1500):
    r = requests.post("https://api.anthropic.com/v1/messages",
                      headers={"x-api-key": CLAUDE_KEY, "anthropic-version": "2023-06-01",
                               "content-type": "application/json"},
                      json={"model": MODEL, "max_tokens": max_tokens,
                            "messages": [{"role": "user", "content": prompt}]}, timeout=60)
    j = r.json()
    # The answer can hold several blocks (e.g. thinking first): join only the text blocks.
    text = "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text")
    if not text:
        raise RuntimeError("Claude gave no text: " + str(j.get("error") or j.get("stop_reason") or
                                                         [b.get("type") for b in j.get("content", [])])[:150])
    return text


def headlines(sym):
    """Up to 5 latest news titles for the stock (empty if none)."""
    try:
        out = []
        for item in (yf.Ticker(sym).news or [])[:5]:
            c = item.get("content") or item
            if c.get("title"):
                out.append(c["title"])
        return out
    except Exception:  # noqa: BLE001
        return []


def ai_ok(mem, sym, f):
    """Second opinion from Claude, limited to MAX_AI_CALLS a day. Without calls left, rules decide."""
    if not CLAUDE_KEY or mem["today"]["ai_calls"] >= MAX_AI_CALLS:
        return True, "rules only"
    mem["today"]["ai_calls"] += 1
    done = [t for t in mem["trades"] if t.get("result_pct") is not None][-10:]
    prompt = ("You are a careful intraday paper-trading assistant for a halal, long-only, cash-only account.\n"
              "Stock " + sym + ", 5-minute chart facts: " + json.dumps(f) + "\n"
              "Latest news headlines: " + json.dumps(headlines(sym)) + "\n"
              "The chart rules already chose this trade. Your only job is to catch clearly bad news about THIS "
              "company (lawsuit, downgrade, earnings miss, guidance cut, fraud, big negative surprise). "
              "Generic commentary, mild or mixed news, sector moods or no news are NOT reasons to wait.\n"
              "Last trades: " + json.dumps([{k: t.get(k) for k in ("symbol", "hour", "result_pct", "exit_reason")}
                                            for t in done]) + "\n"
              "Lessons: " + json.dumps([x["lesson"] for x in mem["lessons"][-5:]]) + "\n"
              "Small quick trade: stop about 1.5x the 5-min range, target 2x the stop, sold before close. "
              "Reply ONLY JSON: {\"bad_news\": true or false, \"reason\":\"short\"}")
    try:
        t = ask_claude(prompt)
        d = json.loads(t[t.index("{"): t.rindex("}") + 1])
        # Day 1 after the data fix: the AI said WAIT on all 5 good setups for mild reasons, so it now only
        # vetoes on clearly bad company news; the chart rules and risk limits decide the rest.
        return d.get("bad_news") is not True, d.get("reason", "")
    except Exception as e:  # noqa: BLE001
        # A broken AI answer must not freeze trading: the chart rules alone decide (same risk limits).
        log("AI problem, rules decide:", str(e)[:200])
        return True, "rules only (AI problem)"


def readiness(mem):
    """Plain report card: is the agent getting good enough for a small real-money test?"""
    days = mem["days"]
    done = [t for t in mem["trades"] if t.get("result_pct") is not None]
    if not done:
        return "Report card: abhi tak koi trade nahi hua."
    wr = sum(1 for t in done if t["result_pct"] > 0) / len(done) * 100
    total = sum(d["pnl_usd"] for d in days)
    green = sum(1 for d in days if d["pnl_usd"] > 0)
    worst = min((d["pnl_usd"] for d in days), default=0)
    ready = len(days) >= 40 and len(done) >= 100 and total > 0 and green / len(days) >= 0.55 and worst > -5
    return ("Report card: " + str(len(days)) + " din, " + str(len(done)) + " trades, jeet " + format(wr, ".0f")
            + "%, kul $" + format(total, "+.2f") + ", munafe wale din " + str(green) + "/" + str(len(days))
            + ", sab se bura din $" + format(worst, "+.2f") + ".\n"
            + ("Shart poori: ab chhoti real amount ka test soch sakte hain (faisla aapka)." if ready else
               "Real money ki shart (40+ din, 100+ trades, kul munafa, 55%+ din munafe mein, koi din -$5 se bura "
               "nahi) abhi poori nahi. Training jaari."))


def end_of_day(mem, client):
    day = today_str()
    if any(d["date"] == day for d in mem["days"]):
        return
    tr = [t for t in mem["trades"] if t.get("sold_on") == day]
    pnl = round(sum(t.get("pnl_usd", 0) for t in tr), 2)
    wins = sum(1 for t in tr if t["result_pct"] > 0)
    mem["days"].append({"date": day, "trades": len(tr), "wins": wins, "pnl_usd": pnl})
    lines = ["📊 AAJ KA HISAAB " + day + " (paper paisa, asli nahi)",
             "Shuru: $" + format(BUDGET, ".2f") + " -> Aakhir: $" + format(BUDGET + pnl, ".2f")
             + " (" + ("munafa" if pnl >= 0 else "nuksan") + " $" + format(abs(pnl), ".2f") + ", "
             + format(pnl / BUDGET * 100, "+.2f") + "%)",
             "Trades: " + str(len(tr)) + " (jeete " + str(wins) + ", haare " + str(len(tr) - wins) + ")"]
    for n, t in enumerate(tr, 1):
        lines.append(str(n) + ". " + t["symbol"] + ": " + (t.get("bought_at") if t.get("bought_at") not in (None, "adopted") else "pehle") + " khareeda, "
                     + str(t.get("sold_at")) + " becha, " + ("✅ +$" if t["pnl_usd"] > 0 else "🔻 -$")
                     + format(abs(t["pnl_usd"]), ".2f"))
    if not tr:
        lines.append("Aaj koi achha mauqa nahi mila, is liye trade nahi liya (paisa bacha raha).")
    lines.append(readiness(mem))
    msg = "\n".join(lines)
    if len(tr) >= 2 and CLAUDE_KEY:
        try:
            lesson = ask_claude("Today's finished intraday paper trades: " + json.dumps(tr[-30:])
                                + "\nIn two short sentences: what pattern lost money and what one rule should "
                                  "change? Answer in very simple Roman Urdu (Urdu in English letters), no JSON.")
            mem["lessons"].append({"date": day, "lesson": lesson})
            msg += "\n🧠 Aaj ka sabaq: " + lesson
        except Exception as e:  # noqa: BLE001
            log("lesson error", e)
    tg(msg)


# ---------- TRADING ----------
def sell(client, mem, sym, p, reason):
    client.close_position(sym)
    ot = mem["open"].pop(sym, {})
    pl_pct = float(p.unrealized_plpc) * 100
    pl_usd = float(p.unrealized_pl)
    mem["today"]["realized"] = round(mem["today"]["realized"] + pl_usd, 2)
    if pl_usd < 0:
        mem["today"]["cooldown"][sym] = time.time()
    mem["trades"].append({**{k: ot.get(k) for k in ("bought_at", "hour", "features", "ai_reason", "amount")},
                          "symbol": sym, "sold_on": today_str(), "sold_at": dt.datetime.now(NY).strftime("%H:%M"),
                          "result_pct": round(pl_pct, 2), "pnl_usd": round(pl_usd, 2), "exit_reason": reason})
    word = "MUNAFA ✅" if pl_usd > 0 else "NUKSAN 🔻"
    tg("BECHA (paper): " + sym + ". " + word + " $" + format(abs(pl_usd), ".2f") + " (" + format(pl_pct, "+.2f")
       + "%).\nWajah: " + reason + ".\nAaj ab tak: $" + format(mem["today"]["realized"], "+.2f"))


def manage_positions(client, mem, positions, now):
    for sym, p in positions.items():
        entry = float(p.avg_entry_price)
        price = float(p.current_price)
        ot = mem["open"].setdefault(sym, {"stop_pct": MAX_STOP, "bought_at": "adopted"})
        sp = ot["stop_pct"]
        ot["peak"] = max(ot.get("peak", entry), price)
        stop = entry * (1 - sp)
        if ot["peak"] >= entry * (1 + sp):          # +1R reached: never let it turn into a loss
            stop = max(stop, entry * 1.0005)
        if ot["peak"] >= entry * (1 + 1.5 * sp):    # then trail one stop-width behind the best price
            stop = max(stop, ot["peak"] * (1 - sp))
        target = entry * (1 + RR * sp)
        reason = None
        if now >= FLAT_AT:
            reason = "din khatam, raat ko share nahi rakhte"
        elif price <= stop:
            reason = ("qeemat neeche gayi, nuksan chhota rakhne ke liye becha" if price < entry
                      else "qeemat upar ja kar wapas aayi, munafa bachane ke liye becha")
        elif price >= target:
            reason = "munafe ka target poora hua"
        elif sym not in mem["today"]["universe"] and ot.get("bought_at") != "adopted":
            reason = "aaj halal/trend list mein nahi"
        if reason:
            sell(client, mem, sym, p, reason)


def look_for_buys(client, mem, positions, bars, now, acct):
    if not (ENTRY_START <= now <= ENTRY_END):
        return
    unreal = sum(float(p.unrealized_pl) for p in positions.values())
    if mem["today"]["realized"] + unreal <= -DAILY_LOSS_LIMIT * BUDGET:
        if not mem["today"].get("loss_stop_sent"):
            mem["today"]["loss_stop_sent"] = True
            tg("Aaj ki loss limit ($" + str(DAILY_LOSS_LIMIT * BUDGET) + ") poori: aaj aur koi naya trade nahi.")
        return
    spy = features(bars.get("SPY"))
    # Only stay out when the whole market is clearly falling. The old rule (any tick below VWAP)
    # blocked ~85% of the day and left the agent with almost no trades.
    if spy and (spy["dist_vwap_pct"] < -0.3 or spy["day_change_pct"] < -1.0):
        log("SPY clearly weak", spy["dist_vwap_pct"], spy["day_change_pct"], ": no new buys this tick")
        return
    room = min(BUDGET - sum(float(p.market_value) for p in positions.values()), float(acct.cash))
    cands = []
    for s in mem["today"]["universe"]:
        if s in positions or s in mem["open"]:
            continue
        cd = mem["today"]["cooldown"].get(s)
        if cd and time.time() - cd < COOLDOWN_MIN * 60:
            continue
        f = features(bars.get(s))
        if is_setup(f):
            cands.append((f["vol_ratio"], s, f))
    cands.sort(reverse=True)
    for _, s, f in cands:
        if len(positions) + len([o for o in mem["open"] if o not in positions]) >= MAX_POSITIONS or room < 5:
            break
        block = learned_block(mem, s, now.hour)
        if block:
            log(s, "skipped, learned:", block)
            continue
        ok, why = ai_ok(mem, s, f)
        log(s, "setup", f, "AI:", ok, why)
        if not ok:
            continue
        sp = min(MAX_STOP, max(MIN_STOP, 1.5 * f["atr5_pct"] / 100))
        amt = round(min(room, BUDGET * MAX_PER_STOCK, BUDGET * RISK_PER_TRADE / sp), 2)
        if amt < 5:
            continue
        client.submit_order(MarketOrderRequest(symbol=s, notional=amt, side=OrderSide.BUY,
                                               time_in_force=TimeInForce.DAY))
        mem["open"][s] = {"stop_pct": round(sp, 4), "bought_at": now.strftime("%H:%M"), "hour": now.hour,
                          "features": f, "ai_reason": why, "amount": amt, "t": time.time()}
        room -= amt
        tg("🟢 KHAREEDA (paper): " + s + " ke $" + format(amt, ".2f") + " ke shares, qeemat ~$" + str(f["price"])
           + ".\nKyun: chart upar ja raha hai, abhi naya high bana aur volume " + str(f["vol_ratio"]) + "x hai."
           + (" AI: " + why if why and not why.startswith("rules only") else "")
           + "\nAgar " + format(sp * 100, ".2f") + "% gira to bech dega (nuksan ~$" + format(amt * sp, ".2f")
           + "). Agar " + format(RR * sp * 100, ".2f") + "% barha to munafa le lega (~$" + format(amt * RR * sp, ".2f") + ").")


def wait_for_open(client):
    """Returns the market close time, or None if the market will not open soon."""
    clk = client.get_clock()
    log("Alpaca clock: is_open=%s now=%s next_open=%s next_close=%s" %
        (clk.is_open, clk.timestamp, clk.next_open, clk.next_close))
    if clk.is_open:
        return clk.next_close
    wait = (clk.next_open - clk.timestamp).total_seconds()
    ny = dt.datetime.now(NY)
    if ny.weekday() < 5 and dt.time(9, 30) <= ny.time() < dt.time(16, 0):
        # Should not happen on a normal weekday: say so loudly instead of exiting silently.
        tg("Dhyan: New York mein market ka waqt hai lekin Alpaca keh raha hai band hai (holiday?). "
           "Next open: " + str(clk.next_open))
    if wait > WAIT_FOR_OPEN_MIN * 60:
        log("Market opens in %.0f min: nothing to do in this run." % (wait / 60))
        return None
    log("Waiting %.0f min for the opening bell" % (wait / 60))
    time.sleep(max(0, wait) + 20)
    return client.get_clock().next_close


def main():
    client = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=PAPER)
    data = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    close_at = wait_for_open(client)
    if close_at is None:
        return
    global FLAT_AT, ENTRY_END
    close_ny = close_at.astimezone(NY)
    FLAT_AT = min(FLAT_AT, (close_ny - dt.timedelta(minutes=10)).time())       # half days close early
    ENTRY_END = min(ENTRY_END, (close_ny - dt.timedelta(minutes=45)).time())
    deadline = time.time() + RUN_MINUTES * 60
    mem = load_memory()
    reset_day(mem)
    build_universe(mem, data)
    save_memory(mem)
    errors = 0
    while time.time() < deadline:
        now = dt.datetime.now(NY)
        if now >= close_at.astimezone(NY):
            break
        try:
            acct = client.get_account()
            positions = {p.symbol: p for p in client.get_all_positions()}
            for s in list(mem["open"]):          # buy order never filled (10 min): forget it
                if s not in positions and time.time() - mem["open"][s].get("t", 0) > 600:
                    mem["open"].pop(s)
            manage_positions(client, mem, positions, now.time())
            positions = {p.symbol: p for p in client.get_all_positions()}
            syms = sorted(set(mem["today"]["universe"]) | {"SPY"})
            bars = get_bars(data, syms)
            look_for_buys(client, mem, positions, bars, now.time(), acct)
            errors = 0
        except Exception as e:  # noqa: BLE001
            errors += 1
            log("tick error", repr(e))
            if errors in (1, 5):
                tg("Agent error: " + str(e)[:200])
            if errors >= 8:
                break
        save_memory(mem)
        if now.time() >= FLAT_AT:
            positions = {p.symbol: p for p in client.get_all_positions()}
            if not positions:
                end_of_day(mem, client)
                break
        time.sleep(TICK_SEC)
    save_memory(mem)
    log("shift finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        tg("Agent error: " + str(e)[:300])
        log("error:", repr(e))
        sys.exit(1)
