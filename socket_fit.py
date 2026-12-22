"""Fixed socket: the adapter NEVER changes; the EXPERT is changed to fit it (a USB socket that every new device is built for).
   Start: the expert that failed the harder swap (expert3, grown from out/tiny2). While it keeps learning its stories and
   facts, it is nudged so that its numbers, passed through a frozen adapter, match Qwen's own numbers on the Rosetta text.
   Socket A = the Rosetta adapter.  Socket B = the practised adapter of version B.  Both stay exactly as they were.
   Control: the same fitting on the base model with NO facts taught ("fitted but untaught").
   socket_fit.py targets fit test       dry run:  SMOKE=1 BASE2=tiny socket_fit.py targets fit test
   Fit first, then teach:  socket_fit.py fit2 test2   (starts from the fitted, untaught copies and teaches the facts
   while holding the fit, so the facts are learned inside the socket's language)
   Questions in the loop:  socket_fit.py practise test3   (the expert, never the socket, practises answering through the
   fixed socket on 120 characters; 30 more choose when to stop; the last 50 are scored once)"""
import json, random, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer
import rosetta as R
import swap2 as S2
from rosetta import DEV, OUT, SMOKE, W2, Exam, Plug, alone, beats, check_split, ends, load_main, question, translate, world

I, J, G_A = S2.I, S2.J, S2.G_A
STEPS = 6 if SMOKE else 2000
RUNS = [("A", True), ("A", False), ("B", True), ("B", False)]  # (socket, taught the facts?)
def run_name(s, taught): return f"socket{s}-{'taught' if taught else 'untaught'}"


def sockets():
    ad = torch.load(f"{OUT}/adapter.pt", map_location=DEV); pr = torch.load(f"{OUT}/practised.pt", map_location=DEV)
    assert (pr["i"], pr["j"]) == (I, J), "both sockets must join the same two layers"
    return {"A": (ad[I, J], G_A), "B": (dict(ad[I, J], W=pr["W"], my=pr["my"]), pr["g"])}, ad[I, J]


@torch.no_grad()
def targets():
    """Qwen's own numbers at every matching word of the Rosetta text, computed once (Qwen is not needed while fitting)."""
    ta = AutoTokenizer.from_pretrained(f"{R.HERE}/out/tokenizer"); tb, b = load_main(); seen, unseen = R.rosetta_text(); out = {}
    for part, texts in (("fit", seen), ("unseen", unseen)):
        rows = []
        for s in texts:
            ia, ea = ends(ta, s, 1); ib, eb = ends(tb, s, 0)
            at = [m.end() for m in re.finditer(r"[A-Za-z0-9]+", s)][2:]; at = [q for q in at if q in ea and q in eb]
            if not at: continue
            hq = b.model(input_ids=torch.tensor([ib], device=DEV), output_hidden_states=True, use_cache=False).hidden_states[J][0, [eb[q] for q in at]]
            rows.append(([0] + ia, [ea[q] for q in at], hq.to(torch.bfloat16).cpu()))
        out[part] = rows
    Q = torch.cat([r[2] for r in out["fit"]]).float(); out["sq"] = Q.std(0) + 1e-4
    print(f"targets: {len(Q)} words to fit, {sum(len(r[1]) for r in out['unseen'])} unseen", flush=True)
    torch.save(out, f"{OUT}/targets.pt")


def through(m, rows, sock):
    """Expert numbers at the matching words, passed through the socket; and Qwen's own numbers there."""
    ids = [r[0] for r in rows]; L = max(map(len, ids))
    x = torch.tensor([i + [0] * (L - len(i)) for i in ids], device=DEV)  # padding at the end never changes earlier words
    h = m.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[I]
    e = torch.cat([h[k, r[1]] for k, r in enumerate(rows)])
    return translate(sock, e), torch.cat([r[2] for r in rows]).to(DEV).float()


@torch.no_grad()
def match(m, sock, T):
    """Share of Qwen's numbers matched through the socket on unseen text (the same measure as rosetta.py fit)."""
    m.eval(); n, s1, s2, sse = 0, 0, 0, 0
    for k in range(0, len(T["unseen"]), 16):
        y, q = through(m, T["unseen"][k:k + 16], sock); y, q = y.double(), q.double()
        n += len(q); s1 = s1 + q.sum(0); s2 = s2 + (q * q).sum(0); sse = sse + ((y - q) ** 2).sum(0)
    return 100 * (1 - sse / (s2 - s1 * s1 / n).clamp_min(1e-9)).mean().item()


def train(sock, taught, name, T, start=None, steps=STEPS, lr=3e-4):
    facts = world(W2)[0]; names = list(facts); r = random.Random(77); torch.manual_seed(77)
    tok, m = S2.load(start or ("expert3" if taught else None)); m = m.float().requires_grad_(True)
    before = match(m, sock, T); m.train(); enc = lambda s: tok.encode(s, add_special_tokens=False)
    old = [[0] + enc(s)[:200] for _, s in zip(range(300 if SMOKE else 8000), R.stories("train"))]
    def doc():  # the same fact lessons as rosetta.py teach
        n = r.choice(names); k = r.sample(R.KINDS, r.choice([1, 2, 4])); out = []
        for q in k:
            start = question(n, q) if r.random() < 0.5 else r.choice(R.SAY[q]).format(n=n)
            out.append(f"{start} {facts[n][q]}.")
        return [0] + enc("\n".join(out))
    def row(make, L=128):
        x = []
        while len(x) < L: x += make()
        return x[:L]
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); t = time.time()
    for i in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (i + 1) / 100) * (1 - i / steps)
        x = torch.tensor(([row(doc) for _ in range(24)] if taught else []) + [row(lambda: r.choice(old)) for _ in range(8)], device=DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            words = m(input_ids=x, labels=x, use_cache=False).loss
            y, q = through(m, r.sample(T["fit"], 8), sock); fit = (((y - q) / T["sq"]) ** 2).mean()
        (words + fit).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
        if i % 250 == 0 or i == steps - 1: print(f"{name} step {i}: words {words.item():.3f}, socket mismatch {fit.item():.3f}, {time.time() - t:.0f}s", flush=True)
    m.eval(); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"{OUT}/{name}.pt")
    res = dict(match_before=before, match_after=match(m, sock, T), alone=alone(tok, m, facts, names))
    print(f"{name}: matched through the socket on unseen text {res['match_before']:.1f}% before, {res['match_after']:.1f}% after; "
          f"expert alone {res['alone']:.1f}% right", flush=True)
    return res


def fit():
    T = torch.load(f"{OUT}/targets.pt"); T["sq"] = T["sq"].to(DEV); socks, _ = sockets()
    res = {run_name(s, t): train(socks[s][0], t, run_name(s, t), T) for s, t in RUNS}
    json.dump(res, open(f"{OUT}/socket-fit.json", "w"), indent=1)


def fit2():
    """Fit first, then teach: the same 3,000 steps of fact lessons as rosetta.py teach, with the socket fit held all along."""
    T = torch.load(f"{OUT}/targets.pt"); T["sq"] = T["sq"].to(DEV); socks, _ = sockets()
    res = {f"socket{s}-fitfirst": train(socks[s][0], True, f"socket{s}-fitfirst", T, start=run_name(s, False), steps=6 if SMOKE else 3000, lr=5e-4)
           for s in socks}
    json.dump(res, open(f"{OUT}/socket-fit2.json", "w"), indent=1)


def test(kind="taught", out="socket"):
    check_split(); facts = world(W2)[0]; names = list(facts)[:6] if SMOKE else list(facts); n = len(names)
    socks, old = sockets(); tb, b = load_main(); t = R.rosetta_text()[1][:5 if SMOKE else 100]
    marks, res, said = {}, dict(alone={}, scores={}, beats={}, passes={}, harm={}, examples=[]), {}
    for s, (p, g) in socks.items():
        tx, xt = S2.load(f"socket{s}-{kind}"); _, xu = S2.load(run_name(s, False))
        E, U = Exam(tx, xt, tb, facts, names), Exam(tx, xu, tb, facts, names); e = E.e[I]
        with torch.no_grad():
            if not marks:
                base = E.logits(b); marks["plain Qwen"] = E.mark(base)
                pl = Plug(b, J); assert torch.equal(E.logits(b, pl, translate(p, e), 0.0), base), "blend 0 changed Qwen"; pl.h.remove()
            pl = Plug(b, J); tries = {"real": translate(p, e), "fitted but untaught": translate(p, U.e[I]), "expert hears another name": translate(p, e[E.wrongrow])}
            if s == "A": tries.update({f"scrambled {q + 1}": translate(old, e, q) for q in range(3)})
            for k, z in tries.items(): marks[f"socket {s} | {k}"] = E.mark(E.logits(b, pl, z, g))
            pl.h.remove()
        res["alone"][s] = alone(tx, xt, facts, names)
        res["harm"][s] = S2.harm(lambda z, p=p: translate(p, z), J, g, tx, xt, tb, b, t)
        print(f"socket {s}: expert alone {res['alone'][s]:.1f}%; Qwen's error on ordinary text {res['harm'][s][0]:.2f} plain, {res['harm'][s][1]:.2f} plugged", flush=True)
        del xt, xu; torch.cuda.empty_cache() if DEV == "cuda" else None
    print(f"\n=== fixed socket: {n * 4} questions about {n} characters\n{'version':45s} right choice   said it freely")
    for k, m in marks.items():
        res["scores"][k] = [100 * m["choice"].mean().item(), 100 * m["free"].mean().item()]; print(f"{k:45s} {res['scores'][k][0]:6.1f}%       {res['scores'][k][1]:6.1f}%")
    for s in socks:
        real = marks[f"socket {s} | real"]["choice"]; others = ["plain Qwen"] + [k for k in marks if k.startswith(f"socket {s} | ") and not k.endswith("| real")]
        for k in others:
            res["beats"][f"socket {s} | real - {k}"] = d = beats(real, marks[k]["choice"], n); print(f"socket {s}: real minus {k.split(' | ')[-1]}: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f})")
        res["passes"][s] = all(res["beats"][f"socket {s} | real - {k}"][1] > 0 for k in others); print(f"socket {s}: {'PASS' if res['passes'][s] else 'no pass'}", flush=True)
    items = [(nm, k) for k in R.KINDS for nm in names]  # the same order Exam uses
    for q in sorted(random.Random(0).sample(range(len(items)), min(24, len(items)))):
        nme, k = items[q]; res["examples"].append([question(nme, k), facts[nme][k]] + [tb.decode([marks[v]["said"][q]]) for v in ("plain Qwen", "socket A | real", "socket B | real")])
    json.dump(res, open(f"{OUT}/{out}.json", "w"), indent=1)


def practise():
    """Fit with questions in the loop. The EXPERT (never the socket, never Qwen) is nudged until Qwen answers questions about the
       120 practice characters correctly through the fixed socket, while it keeps its stories, facts and socket fit.
       Control: the fitted copy that was never taught the facts, given exactly the same question practice."""
    T = torch.load(f"{OUT}/targets.pt"); T["sq"] = T["sq"].to(DEV); socks, _ = sockets(); tb, b = load_main()
    facts, tr, dv, te = world(W2); assert not (set(tr) & set(dv) or set(tr) & set(te) or set(dv) & set(te)); res = {}
    for s, (p, g) in socks.items():
        for taught in (True, False):
            name = f"socket{s}-practised" + ("" if taught else "-untaught")
            res[name] = practise_one(p, g, f"socket{s}-fitfirst" if taught else run_name(s, False), name, taught, T, tb, b, facts, tr, dv[:4] if SMOKE else dv)
    json.dump(res, open(f"{OUT}/socket-practice.json", "w"), indent=1)


def practise_one(p, g, start, name, taught, T, tb, b, facts, tr, dv):
    r = random.Random(78); torch.manual_seed(78); tok, m = S2.load(start); m = m.float().requires_grad_(True)
    enc = lambda s: tok.encode(s, add_special_tokens=False); f = R.firsts(tb); everyone = list(facts)
    items = [(n, k) for k in R.KINDS for n in tr]; qs = [question(n, k) for n, k in items]
    xe, ae = R.pad([[0] + enc(q) for q in qs]); xq, aq = R.pad([tb.encode(q, add_special_tokens=False) for q in qs])
    gold = torch.tensor([f[k][R.WORDS[k].index(facts[n][k])] for n, k in items], device=DEV)
    old = [[0] + enc(s)[:200] for _, s in zip(range(300 if SMOKE else 8000), R.stories("train"))]
    def doc():  # the same fact lessons as rosetta.py teach, about all 200 characters: the expert's own knowledge
        n = r.choice(everyone); k = r.sample(R.KINDS, r.choice([1, 2, 4])); out = []
        for q in k:
            start = question(n, q) if r.random() < 0.5 else r.choice(R.SAY[q]).format(n=n)
            out.append(f"{start} {facts[n][q]}.")
        return [0] + enc("\n".join(out))
    def row(make, L=128):
        x = []
        while len(x) < L: x += make()
        return x[:L]
    plug = Plug(b, J)
    def dev_score():  # right choice on the 30 settings characters, never practised on
        m.eval(); D = Exam(tok, m, tb, facts, dv)
        with torch.no_grad(): v = 100 * D.mark(D.logits(b, plug, translate(p, D.e[I]), g))["choice"].mean().item()
        m.train(); return v
    steps, every = (4, 2) if SMOKE else (400, 50)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01); best = (-1.0, None, 0); t = time.time(); first = None
    for i in range(steps + 1):
        if i % every == 0:
            v = dev_score(); first = v if first is None else first
            if v > best[0]: best = (v, {k: w.detach().cpu().clone() for k, w in m.state_dict().items()}, i)
            print(f"{name} step {i}: {v:.1f}% right on the 30 settings characters, {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gg in opt.param_groups: gg["lr"] = 2e-4 * min(1, (i + 1) / 50) * (1 - i / steps)
        for sel in torch.randint(len(qs), (48,), device=DEV).split(12):  # 48 questions per round, in groups of 12 to fit in memory
            rows = torch.arange(len(sel), device=DEV)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                h = m.model(input_ids=xe[sel], output_hidden_states=True, use_cache=False).hidden_states[I][rows, ae[sel]]
            plug.v = (rows, aq[sel], translate(p, h), g)
            out = b.model(input_ids=xq[sel], use_cache=False).last_hidden_state[rows, aq[sel]]; plug.v = None
            (F.cross_entropy(b.lm_head(out).float(), gold[sel]) / 4).backward()  # flows back through Qwen and the socket, changes neither
        x = torch.tensor(([row(doc) for _ in range(24)] if taught else []) + [row(lambda: r.choice(old)) for _ in range(8)], device=DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            words = m(input_ids=x, labels=x, use_cache=False).loss
            y, q = through(m, r.sample(T["fit"], 8), p); fit = (((y - q) / T["sq"]) ** 2).mean()
        (words + fit).backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
    plug.h.remove(); m.load_state_dict(best[1]); m.eval(); torch.save(best[1], f"{OUT}/{name}.pt")
    res = dict(dev_before=first, dev_best=best[0], best_step=best[2], match=match(m, p, T), alone=alone(tok, m, facts, everyone))
    print(f"{name}: settings characters {first:.1f}% before practice, best {best[0]:.1f}% at step {best[2]}; "
          f"matched through the socket {res['match']:.1f}%; expert alone {res['alone']:.1f}%", flush=True)
    return res


def test3():
    """The practised experts, scored once on the 50 final characters they never practised on."""
    facts, tr, dv, te = world(W2); assert not (set(tr) & set(te) or set(dv) & set(te))
    names = te[:6] if SMOKE else te; n = len(names)
    socks, old = sockets(); tb, b = load_main(); t = R.rosetta_text()[1][:5 if SMOKE else 100]
    marks, res = {}, dict(alone={}, scores={}, beats={}, passes={}, harm={}, examples=[])
    for s, (p, g) in socks.items():
        tx, xp = S2.load(f"socket{s}-practised"); _, xu = S2.load(f"socket{s}-practised-untaught"); _, xf = S2.load(f"socket{s}-fitfirst")
        E, U, B = Exam(tx, xp, tb, facts, names), Exam(tx, xu, tb, facts, names), Exam(tx, xf, tb, facts, names); e = E.e[I]
        with torch.no_grad():
            if not marks: marks["plain Qwen"] = E.mark(E.logits(b))
            pl = Plug(b, J)
            tries = {"real": translate(p, e), "practised but untaught": translate(p, U.e[I]), "expert hears another name": translate(p, e[E.wrongrow]),
                     "before question practice": translate(p, B.e[I])}
            if s == "A": tries.update({f"scrambled {q + 1}": translate(old, e, q) for q in range(3)})
            for k, z in tries.items(): marks[f"socket {s} | {k}"] = E.mark(E.logits(b, pl, z, g))
            pl.h.remove()
        res["alone"][s] = alone(tx, xp, facts, names)
        res["harm"][s] = S2.harm(lambda z, p=p: translate(p, z), J, g, tx, xp, tb, b, t)
        print(f"socket {s}: expert alone {res['alone'][s]:.1f}%; Qwen's error on ordinary text {res['harm'][s][0]:.2f} plain, {res['harm'][s][1]:.2f} plugged", flush=True)
        del xp, xu, xf; torch.cuda.empty_cache() if DEV == "cuda" else None
    print(f"\n=== questions in the loop: {n * 4} questions about {n} final characters\n{'version':45s} right choice   said it freely")
    for k, m in marks.items():
        res["scores"][k] = [100 * m["choice"].mean().item(), 100 * m["free"].mean().item()]; print(f"{k:45s} {res['scores'][k][0]:6.1f}%       {res['scores'][k][1]:6.1f}%")
    for s in socks:
        real = marks[f"socket {s} | real"]["choice"]
        others = ["plain Qwen"] + [k for k in marks if k.startswith(f"socket {s} | ") and not k.endswith(("| real", "| before question practice"))]
        for k in others + [f"socket {s} | before question practice"]:
            res["beats"][f"socket {s} | real - {k}"] = d = beats(real, marks[k]["choice"], n); print(f"socket {s}: real minus {k.split(' | ')[-1]}: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f})")
        res["passes"][s] = all(res["beats"][f"socket {s} | real - {k}"][1] > 0 for k in others); print(f"socket {s}: {'PASS' if res['passes'][s] else 'no pass'}", flush=True)
    items = [(nm, k) for k in R.KINDS for nm in names]
    for q in sorted(random.Random(0).sample(range(len(items)), min(24, len(items)))):
        nme, k = items[q]; res["examples"].append([question(nme, k), facts[nme][k]] + [tb.decode([marks[v]["said"][q]]) for v in ("plain Qwen", "socket A | real", "socket B | real")])
    json.dump(res, open(f"{OUT}/socket3.json", "w"), indent=1)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(f"##### {c}", flush=True); {"targets": targets, "fit": fit, "test": test, "fit2": fit2, "test2": lambda: test("fitfirst", "socket2"),
         "practise": practise, "test3": test3}[c]()
