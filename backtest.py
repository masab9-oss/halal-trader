"""Weekly backtest of the trader's chart rules (no AI, no real orders), on ~6 years split into
periods, with intraday stops/targets and 0.1% cost per trade. Rules = the live agent's rules:
trend + momentum filters, S&P 500 above its 50-day average, stop = 1.5 x ATR, target = 2 x stop.
Sends a short summary to Telegram."""
import ast
import os
import re

import pandas as pd
import requests
import yfinance as yf

WATCH = ast.literal_eval(re.search(r"WATCH = (\[.*?\])", open("trader.py").read(), re.S).group(1))
ATR_K, RR, COST = 1.5, 2.0, 0.001


def trades(px, spy, spy50):
    c, h, l = px["Close"], px["High"], px["Low"]
    ma20, ma50, hi = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(126).max()
    vol = c.pct_change().rolling(20).std()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() / c
    out, i, n = [], 130, len(c)
    while i < n - 1:
        d, last = c.index[i], c.iloc[i]
        ok = (last > ma20.iloc[i] and last > ma50.iloc[i] and last > c.iloc[i - 20] and last / hi.iloc[i] > 0.75
              and vol.iloc[i] < 0.03 and last / c.iloc[i - 5] < 1.15 and d in spy.index and spy[d] > spy50[d])
        if not ok:
            i += 1
            continue
        s = max(0.015, ATR_K * atr.iloc[i])
        stop, target, j, ex = last * (1 - s), last * (1 + RR * s), i + 1, None
        while j < n:
            if l.iloc[j] <= stop:
                ex = stop
                break
            if h.iloc[j] >= target:
                ex = target
                break
            j += 1
        if ex is None:
            break
        out.append((d.year, ex / last - 1 - COST))
        i = j + 1
    return out


def main():
    data = yf.download(WATCH + ["SPY"], period="6y", auto_adjust=True, progress=False, group_by="ticker")
    spy = data["SPY"]["Close"].dropna()
    spy50 = spy.rolling(50).mean()
    rows = []
    for s in WATCH:
        try:
            rows += [(s, y, r) for y, r in trades(data[s][["High", "Low", "Close"]].dropna(), spy, spy50)]
        except Exception as e:  # noqa: BLE001
            print(s, "failed", e)
    df = pd.DataFrame(rows, columns=["s", "y", "r"])
    lines = ["Backtest (6 saal, 45 stocks, sirf chart rules, fees ke baad):"]
    for y in sorted(df.y.unique()):
        x = df[df.y == y].r
        lines.append(f"{y}: {len(x)} trades, jeet {(x > 0).mean() * 100:.0f}%, ausat {x.mean() * 100:+.2f}%")
    x = df.r
    lines.append(f"Kul: {len(x)} trades, jeet {(x > 0).mean() * 100:.0f}%, ausat {x.mean() * 100:+.2f}% har trade")
    lines.append("Note: purana data mustaqbil ki guarantee nahi.")
    msg = "\n".join(lines)
    print(msg)
    tok, chat = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if tok and chat:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", data={"chat_id": chat, "text": msg}, timeout=20)


if __name__ == "__main__":
    main()
