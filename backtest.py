"""Backtest of the trader's chart rules on the last 2 years (no AI, no real orders).
Rules: buy when price is above its 20 and 50 day averages, rising over 20 days, within 25% of the
6-month high, daily swing under 3%, not up more than 15% in 5 days; sell at +4% or -2%.
Sends a short summary to Telegram."""
import ast
import os
import re

import requests
import yfinance as yf

WATCH = ast.literal_eval(re.search(r"WATCH = (\[.*?\])", open("trader.py").read(), re.S).group(1))

TP, SL = 0.04, 0.02


def run(sym):
    px = yf.Ticker(sym).history(period="2y")["Close"]
    wins = losses = 0
    total = 0.0
    i, n = 130, len(px)
    while i < n - 1:
        w = px.iloc[: i + 1]
        last = float(w.iloc[-1])
        ret = w.pct_change().dropna()
        ok = (last > w.tail(20).mean() and last > w.tail(50).mean()
              and last > float(w.iloc[-21]) and last / float(w.tail(126).max()) > 0.75
              and float(ret.tail(20).std()) < 0.03 and last / float(w.iloc[-6]) < 1.15)
        if not ok:
            i += 1
            continue
        j = i + 1
        while j < n:
            ch = float(px.iloc[j]) / last - 1
            if ch >= TP or ch <= -SL:
                break
            j += 1
        if j >= n:
            break
        ch = float(px.iloc[j]) / last - 1
        total += ch
        wins, losses = (wins + 1, losses) if ch > 0 else (wins, losses + 1)
        i = j + 1
    return wins, losses, total


def main():
    W = L = 0
    T = 0.0
    best = []
    for s in WATCH:
        try:
            w, l, t = run(s)
        except Exception as e:  # noqa: BLE001
            print(s, "failed", e)
            continue
        W, L, T = W + w, L + l, T + t
        if w + l:
            best.append((t, s, w, l))
    best.sort(reverse=True)
    trades = W + L
    msg = (f"Backtest (2 saal, sirf chart rules, {len(WATCH)} stocks):\n"
           f"Trades: {trades}, jeet: {W}, haar: {L}, jeet ki sharah: {W / trades * 100:.0f}%\n"
           f"Har trade ka ausat: {T / trades * 100:.2f}%\n"
           f"Sab se achhe: " + ", ".join(f"{s} ({t * 100:.0f}%)" for t, s, _, _ in best[:5]) + "\n"
           f"Sab se bure: " + ", ".join(f"{s} ({t * 100:.0f}%)" for t, s, _, _ in best[-5:]) + "\n"
           "Note: purana data mustaqbil ki guarantee nahi.") if trades else "Backtest: koi trade nahi bani."
    print(msg)
    tok, chat = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if tok and chat:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": msg}, timeout=20)


if __name__ == "__main__":
    main()
