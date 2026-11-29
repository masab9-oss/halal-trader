import json, os, requests, datetime
import yfinance as yf
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# Keys come from GitHub Secrets, nothing is written here
ALPACA_KEY = os.environ["ALPACA_KEY"]
ALPACA_SECRET = os.environ["ALPACA_SECRET"]
TG_TOKEN = os.environ["TG_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]
CLAUDE_KEY = os.environ["CLAUDE_KEY"]
BUDGET = 100.0

PAPER = True
MODEL = "claude-haiku-5-5"
MEMORY_FILE = "trade_memory.json"
TAKE_PROFIT = 0.04             # sell at +4%
STOP_LOSS = 0.02               # cut the loss at -2% (we aim to win 2x what we risk)
MAX_PER_STOCK = 0.25          # up to 4 different stocks, spread the risk
SHORTLIST = 6                 # only the 6 strongest charts go to Claude (keeps API cost low)
MIN_CONFIDENCE = 70
HELD = []
RULES = (
    "Trading rulebook (risk management first):\n"
    "1. Protect capital: never risk more than 2% on a trade; cut losses quickly, let winners run.\n"
    "2. Only buy with the trend: price above its 20 and 50 day averages; never catch a falling knife.\n"
    "3. Reward must be at least 2x the risk (we sell at +4% or -2%).\n"
    "4. Avoid very jumpy stocks (daily swing above 3%) and stocks that just jumped more than 15% in 5 days (chasing).\n"
    "5. Avoid buying right before earnings or big news when unsure; when in doubt, WAIT. Missing a trade costs nothing.\n"
    "6. Spread risk across different sectors; do not hold several stocks that move together.\n"
    "7. Learn from the record: if a pattern lost money before, do not repeat it.\n")
IMPURE = {"AAPL": 3.5}        # known impure-income % (overrides the automatic estimate)
# Big, liquid companies to watch. Each one must still pass the halal check every day.
WATCH = ["AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA", "AVGO", "ADBE", "CRM", "AMD", "QCOM",
         "TXN", "INTC", "CSCO", "NOW", "INTU", "AMAT", "LRCX", "KLAC", "ASML", "ADI", "MU", "PANW", "ANET",
         "JNJ", "LLY", "MRK", "PFE", "TMO", "DHR", "ISRG", "ABT", "MDT", "NKE", "HD", "LOW", "PG", "PEP",
         "CAT", "DE", "HON", "LIN", "XOM", "CVX"]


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
    except Exception:
        return None


def shortlist(skip):
    """Strongest healthy charts first: above 20 and 50 day averages, rising over 20 days,
    not crashed (within 25% of the 6-month high)."""
    good = []
    for s in WATCH:
        if s in skip:
            continue
        d = study(s)
        if d and d["above_20d_avg"] and d["above_50d_avg"] and d["change_20d_pct"] > 0 \
                and d["drop_from_6m_high_pct"] > -25:
            good.append((d["change_20d_pct"], s))
    good.sort(reverse=True)
    return [s for _, s in good[:SHORTLIST]]
HARAM_WORDS = ["alcohol", "brewers", "wineries", "distillers", "tobacco",
               "gambling", "casinos", "banks", "credit services",
               "insurance", "mortgage", "capital markets", "asset management"]

def tg(msg):
    try:
        requests.post("https://api.telegram.org/bot" + TG_TOKEN + "/sendMessage",
                      data={"chat_id": TG_CHAT_ID, "text": msg}, timeout=10)
    except Exception as e:
        print("telegram error", e)

# ---------- MEMORY ----------
def load_memory():
    if os.path.exists(MEMORY_FILE):
        return json.load(open(MEMORY_FILE))
    return {"trades": [], "lessons": []}

def save_memory(m):
    json.dump(m, open(MEMORY_FILE, "w"), indent=1)

def win_rate(m):
    done = [t for t in m["trades"] if t.get("result_pct") is not None]
    if not done:
        return "no finished trades yet"
    wins = sum(1 for t in done if t["result_pct"] > 0)
    return str(wins) + " wins out of " + str(len(done))

# ---------- HALAL CHECK ----------
# Returns (status, reason). status: True = halal, False = not halal,
# None = data not available (we do NOT sell or buy on missing data).
def halal_check(sym):
    try:
        info = yf.Ticker(sym).info
    except Exception as e:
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
    return True, "passed (debt " + format(debt * 100, ".1f") + "%, cash " + format(cash * 100, ".1f") + "%)"

# ---------- CHART STUDY ----------
def study(sym):
    try:
        px = yf.Ticker(sym).history(period="6mo")["Close"]
    except Exception:
        return None
    if len(px) < 50:
        return None
    last = float(px.iloc[-1])
    ret = px.pct_change().dropna()
    return {
        "price": round(last, 2),
        "change_5d_pct": round((last / float(px.iloc[-6]) - 1) * 100, 2),
        "change_20d_pct": round((last / float(px.iloc[-21]) - 1) * 100, 2),
        "above_20d_avg": bool(last > px.tail(20).mean()),
        "above_50d_avg": bool(last > px.tail(50).mean()),
        "daily_swing_pct": round(float(ret.tail(20).std()) * 100, 2),
        "drop_from_6m_high_pct": round((last / float(px.max()) - 1) * 100, 2),
    }

# ---------- CLAUDE THINKS ----------
def ask_claude(prompt):
    r = requests.post("https://api.anthropic.com/v1/messages",
        headers={"x-api-key": CLAUDE_KEY, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": MODEL, "max_tokens": 500,
              "messages": [{"role": "user", "content": prompt}]}, timeout=60)
    return r.json()["content"][0]["text"]

def headlines(sym):
    """Up to 5 latest news titles for the stock (empty if none)."""
    try:
        out = []
        for item in (yf.Ticker(sym).news or [])[:5]:
            c = item.get("content") or item
            if c.get("title"):
                out.append(c["title"])
        return out
    except Exception:
        return []


def decide(sym, data, mem):
    prompt = (
        "You are a careful paper-trading assistant for a halal, long-only, cash-only account.\n"
        "Stock: " + sym + "\nChart facts: " + json.dumps(data) + "\n"
        "Latest news headlines: " + json.dumps(headlines(sym)) + "\n"
        "Past record: " + win_rate(mem) + "\n"
        "Recent trades: " + json.dumps(mem["trades"][-8:]) + "\n"
        "Lessons learned so far: " + json.dumps(mem["lessons"][-5:]) + "\n\n"
        + RULES + "\nCurrently held: " + ", ".join(HELD) + "\n"
        "Decide if we should BUY now. Think about the risk of loss and the chance of profit, and about the news (skip on bad news), "
        "and avoid repeating past mistakes. Reply ONLY as JSON with keys: "
        "action (BUY or WAIT), confidence (0-100), loss_risk (LOW, MEDIUM or HIGH), "
        "profit_chance (LOW, MEDIUM or HIGH), reason (one short sentence).")
    text = ask_claude(prompt)
    return json.loads(text[text.index("{"): text.rindex("}") + 1])

def weekly_review(mem):
    done = [t for t in mem["trades"] if t.get("result_pct") is not None][-20:]
    if len(done) < 3:
        return
    text = ask_claude("Here are our finished paper trades: " + json.dumps(done)
        + "\nIn two short sentences, what mistake pattern do you see and what one rule should change? "
        "Plain words, no JSON.")
    mem["lessons"].append({"date": str(datetime.date.today()), "lesson": text})
    tg("Weekly lesson: " + text)

# ---------- MAIN ----------
def main():
    client = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=PAPER)
    if not client.get_clock().is_open:
        tg("Market is closed today. No trades.")
        return
    mem = load_memory()
    acct = client.get_account()
    positions = {p.symbol: p for p in client.get_all_positions()}
    HELD[:] = list(positions)

    # SELL: real held shares only, never short
    for sym, p in positions.items():
        pl = float(p.unrealized_plpc)
        ok, why = halal_check(sym)
        reason = None
        if pl >= TAKE_PROFIT:
            reason = "take-profit reached"
        elif pl <= -STOP_LOSS:
            reason = "stop-loss reached"
        elif ok is False:
            reason = "no longer halal: " + why
        if reason:
            client.submit_order(MarketOrderRequest(symbol=sym, qty=float(p.qty),
                side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
            for t in reversed(mem["trades"]):
                if t["symbol"] == sym and t.get("result_pct") is None:
                    t["result_pct"] = round(pl * 100, 2)
                    t["sold_on"] = str(datetime.date.today())
                    break
            tg("SOLD " + sym + " | result " + format(pl * 100, ".2f") + "% | $"
               + format(float(p.unrealized_pl), ".2f") + " | reason: " + reason)
        else:
            tg("HOLD " + sym + " | now " + format(pl * 100, ".2f") + "% | no sell signal yet")

    # BUY: study, ask Claude, remember
    invested = sum(float(p.market_value) for p in positions.values())
    room = min(BUDGET - invested, float(acct.cash))
    picks = shortlist(set(positions))
    tg("Today's shortlist (strongest charts): " + (", ".join(picks) or "none"))
    for sym in picks:
        if sym in positions:
            tg(sym + ": SKIPPED. Already holding it.")
            continue
        if room < 5:
            tg(sym + ": SKIPPED. Budget used up (room $" + format(room, ".2f") + ").")
            continue
        ok, why = halal_check(sym)
        if ok is not True:
            tg(sym + ": SKIPPED. Halal check: " + why)
            continue
        data = study(sym)
        if not data:
            tg(sym + ": SKIPPED. Not enough chart data.")
            continue
        try:
            d = decide(sym, data, mem)
        except Exception as e:
            tg(sym + ": SKIPPED. Claude answer problem: " + str(e)[:100])
            continue
        tg(sym + ": " + d["action"] + " (confidence " + str(d["confidence"]) + "), loss risk "
           + d["loss_risk"] + ", profit chance " + d["profit_chance"] + ". Reason: " + d["reason"])
        if d["action"] == "BUY" and d["confidence"] >= MIN_CONFIDENCE and d["loss_risk"] != "HIGH":
            amt = round(min(room, BUDGET * MAX_PER_STOCK), 2)
            client.submit_order(MarketOrderRequest(symbol=sym, notional=amt,
                side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
            mem["trades"].append({"symbol": sym, "bought_on": str(datetime.date.today()),
                "amount": amt, "chart": data, "claude_reason": d["reason"], "result_pct": None})
            tg("BOUGHT $" + str(amt) + " of " + sym)
            room -= amt
        else:
            tg(sym + ": NOT BOUGHT. Confidence or risk did not meet our rules (need confidence "
               + str(MIN_CONFIDENCE) + "+ and loss risk not HIGH).")

    if datetime.date.today().weekday() == 4:
        weekly_review(mem)
    save_memory(mem)
    tg("Daily report: account value $" + format(float(acct.equity), ",.2f")
       + ". Record: " + win_rate(mem) + ". Purify dividends/gains with your scholar.")

try:
    main()
except Exception as e:
    tg("Agent error: " + str(e))
    print("error:", e)
