import json, sys
D = json.load(open("/tmp/claude-0/s/078562749754/scratchpad/bibliometria/data/topic_scan_typed.json"))
G = {int(k): v for k, v in D["global_totals"].items()}
rows = []
for t, o in D["topics"].items():
    c = {int(k): v for k, v in o["counts"].items()}
    g = lambda y: c.get(y, 0)
    if g(2025) < 150: continue
    base16 = max(g(2016), 1); base19 = max(g(2019), 1)
    r_16_25 = g(2025) / base16
    r_19_25 = g(2025) / base19
    norm = (g(2025) / G[2025]) / (base16 / G[2016])
    cagr_19_25 = (g(2025) / base19) ** (1 / 6) - 1
    cagr_22_25 = (g(2025) / max(g(2022), 1)) ** (1 / 3) - 1
    cagr_16_19 = (base19 / base16) ** (1 / 3) - 1
    rows.append(dict(t=t, name=o["name"], sub=D["subfields"][o["subfield"]], c=c, r1625=r_16_25, r1925=r_19_25, norm=norm,
                     cagr1925=cagr_19_25, cagr2225=cagr_22_25, cagr1619=cagr_16_19))
key = sys.argv[1] if len(sys.argv) > 1 else "r1925"
maxbase = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
rows = [r for r in rows if r["c"].get(2019, 0) <= maxbase]
rows.sort(key=lambda r: -r[key])
print(f"{'ID':7} {'topic':55} {'subfield':22} " + " ".join(f"{y:>6}" for y in (2015,2016,2019,2022,2025,2026)) + "  x16-25 x19-25 norm16-25 CAGR19-25 CAGR22-25")
for r in rows[:int(sys.argv[3]) if len(sys.argv) > 3 else 60]:
    print(f"{r['t']:7} {r['name'][:55]:55} {r['sub'][:22]:22} " + " ".join(f"{r['c'].get(y,0):>6}" for y in (2015,2016,2019,2022,2025,2026)) +
          f"  {r['r1625']:6.1f} {r['r1925']:6.1f} {r['norm']:8.1f} {100*r['cagr1925']:8.0f}% {100*r['cagr2225']:8.0f}%")
print(len(rows), "topics con >=150 en 2025")
