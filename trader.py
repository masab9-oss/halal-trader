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
TAKE_PROFIT = 0.015
STOP_LOSS = 0.01
MAX_PER_STOCK = 0.5
MIN_CONFIDENCE = 65
IMPURE = {"AAPL": 3.5}
UNIVERSE = [s for s, v in IMPURE.items() if v < 5]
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
def halal(sym):
    info = yf.Ticker(sym).info
    ind = (str(info.get("sector", "")) + " " + str(info.get("industry", ""))).lower()
    if any(w in ind for w in HARAM_WORDS):
        return False
    cap = info.get("marketCap") or 0
    if cap <= 0:
        return False
    if (info.get("totalDebt") or 0) / cap >= 0.33:
        return False
    if (info.get("totalCash") or 0) / cap >= 0.33:
        return False
    return IMPURE.get(sym, 100) < 5

# ---------- CHART STUDY ----------
def study(sym):
    px = yf.Ticker(sym).history(period="6mo")["Close"]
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

def decide(sym, data, mem):
    prompt = (
        "You are a careful paper-trading assistant for a halal, long-only, cash-only account.\n"
        "Stock: " + sym + "\nChart facts: " + json.dumps(data) + "\n"
        "Past record: " + win_rate(mem) + "\n"
        "Recent trades: " + json.dumps(mem["trades"][-8:]) + "\n"
        "Lessons learned so far: " + json.dumps(mem["lessons"][-5:]) + "\n\n"
        "Decide if we should BUY now. Think about the risk of loss and the chance of profit, "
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

    # SELL: real held shares only, never short
    for sym, p in positions.items():
        pl = float(p.unrealized_plpc)
        if pl >= TAKE_PROFIT or pl <= -STOP_LOSS or not halal(sym):
            client.submit_order(MarketOrderRequest(symbol=sym, qty=float(p.qty),
                side=OrderSide.SELL, time_in_force=TimeInForce.DAY))
            for t in reversed(mem["trades"]):
                if t["symbol"] == sym and t.get("result_pct") is None:
                    t["result_pct"] = round(pl * 100, 2)
                    t["sold_on"] = str(datetime.date.today())
                    break
            tg("SOLD " + sym + " | result " + format(pl * 100, ".2f") + "% | $"
               + format(float(p.unrealized_pl), ".2f"))

    # BUY: study, ask Claude, remember
    invested = sum(float(p.market_value) for p in positions.values())
    room = min(BUDGET - invested, float(acct.cash))
    for sym in UNIVERSE:
        if sym in positions or room < 5 or not halal(sym):
            continue
        data = study(sym)
        if not data:
            continue
        d = decide(sym, data, mem)
        tg(sym + ": " + d["action"] + " (confidence " + str(d["confidence"]) + "), loss risk "
           + d["loss_risk"] + ", profit chance " + d["profit_chance"] + ". " + d["reason"])
        if d["action"] == "BUY" and d["confidence"] >= MIN_CONFIDENCE and d["loss_risk"] != "HIGH":
            amt = round(min(room, BUDGET * MAX_PER_STOCK), 2)
            client.submit_order(MarketOrderRequest(symbol=sym, notional=amt,
                side=OrderSide.BUY, time_in_force=TimeInForce.DAY))
            mem["trades"].append({"symbol": sym, "bought_on": str(datetime.date.today()),
                "amount": amt, "chart": data, "claude_reason": d["reason"], "result_pct": None})
            tg("BOUGHT $" + str(amt) + " of " + sym)
            room -= amt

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
