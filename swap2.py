"""Harder swap: an expert grown from a DIFFERENT starting model (out/tiny2: same recipe and data, other random start and
   data order), taught the same 200 characters as expert 2, then plugged into the UNCHANGED adapter.
   Also two re-sockets built from the Rosetta text alone (no questions, no practice):
     fresh adapter   new expert -> Qwen
     bridge          new expert -> old expert, then the practised adapter of version B
   swap2.py teach fit test          dry run:  SMOKE=1 BASE2=<some small model in out/> swap2.py teach fit test"""
import json, os, random, re, sys, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import rosetta as R
from rosetta import DEV, OUT, SMOKE, W2, Exam, Plug, Sums, alone, beats, check_split, ends, load_main, question, translate, world

BASE2, NAME = os.environ.get("BASE2", "tiny2"), "expert3"
I, J, G_A = json.load(open(f"{OUT}/results.json"))["settings"]["real"]  # the layers and blend version A chose before, kept fixed


def home2():
    return (AutoTokenizer.from_pretrained(f"{R.HERE}/out/tokenizer"),
            AutoModelForCausalLM.from_pretrained(f"{R.HERE}/out/{BASE2}").eval().requires_grad_(False))
def load(name=None):
    tok, m = home2()
    if name: m.load_state_dict(torch.load(f"{OUT}/{name}.pt", map_location="cpu"))
    return tok, m.to(DEV).eval().requires_grad_(False)


def teach():
    """Same characters, same lessons as expert 2; only the starting model is different."""
    keep = R.home; R.home = home2
    try: a = R.teach(W2, NAME)
    finally: R.home = keep
    if a < 90 and not SMOKE: sys.exit("the new expert did not learn its facts well enough: stopping here")


@torch.no_grad()
def fit():
    pr = torch.load(f"{OUT}/practised.pt", map_location=DEV); assert pr["i"] == I, "the bridge assumes A and B use the same expert layer"
    ta, x3 = load(NAME); _, x1 = R.load_expert("expert1"); tb, b = load_main(); seen, unseen = R.rosetta_text()
    gens = [torch.Generator().manual_seed(q) for q in (11, 12, 13)]; S, V, t = Sums(), Sums(), time.time()
    def read(texts, into, sh):
        A, B, n = [], [], 0
        for k, s in enumerate(texts):
            ia, ea = ends(ta, s, 1); ib, eb = ends(tb, s, 0)
            at = [m.end() for m in re.finditer(r"[A-Za-z0-9]+", s)][2:]; at = [q for q in at if q in ea and q in eb]
            x, pa = torch.tensor([[0] + ia], device=DEV), [ea[q] for q in at]
            h3 = x3.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[I][0, pa].double()
            h1 = x1.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states[I][0, pa].double()
            hq = b.model(input_ids=torch.tensor([ib], device=DEV), output_hidden_states=True, use_cache=False).hidden_states[J][0, [eb[q] for q in at]].double()
            A.append((h3, h1)); B.append(hq); n += len(pa)
            if n > 4000 or k == len(texts) - 1:
                X3, X1 = torch.cat([p[0] for p in A]), torch.cat([p[1] for p in A])
                into.feed({"new": X3, "old": X1}, {"qwen": torch.cat(B), "old": X1}, sh); A, B, n = [], [], 0
            if (k + 1) % 500 == 0: print(f"{k + 1} texts read, {time.time() - t:.0f}s", flush=True)
    read(seen, S, gens); read(unseen, V, ())
    def solve(i, j):  # the same least-squares fit as rosetta.py
        mx = S.s["x", i] / S.n; C = S.s["xx", i] / S.n - mx[:, None] * mx; sx = C.diagonal().sqrt() + 1e-6
        Cn = C / sx[:, None] / sx + 0.003 * torch.eye(len(mx), device=DEV); my = S.s["y", j] / S.n
        W = [torch.linalg.solve(Cn, (S.s["xy", i, j, q] / S.n - mx[:, None] * my) / sx[:, None]) for q in range(4)]
        return dict(mx=mx.float(), sx=sx.float(), my=my.float(), W=W[0].float(), wrong=[w.float() for w in W[1:]])
    def r2(p, i, j, w=None):  # share of the target's numbers explained on unseen text, for any adapter
        Wm = p["W"] if w is None else p["wrong"][w]; c = Wm.double() / p["sx"].double()[:, None]; o = p["my"].double() - p["mx"].double() @ c
        sxv, sy = V.s["x", i] / V.n, V.s["y", j] / V.n; vy = V.s["yy", j] / V.n - sy ** 2
        e = V.s["yy", j] / V.n - 2 * ((c * (V.s["xy", i, j, 0] / V.n)).sum(0) + o * sy) + (c * (V.s["xx", i] / V.n @ c)).sum(0) + 2 * o * (sxv @ c) + o * o
        return 100 * (1 - e / vy.clamp_min(1e-9)).mean().item()
    old = torch.load(f"{OUT}/adapter.pt", map_location=DEV)[I, J]; new, bridge = solve("new", "qwen"), solve("new", "old")
    fits = {"old adapter, old expert -> Qwen": r2(old, "old", "qwen"), "old adapter, NEW expert -> Qwen": r2(old, "new", "qwen"),
            "fresh adapter, new expert -> Qwen": r2(new, "new", "qwen"), "fresh adapter, scrambled": r2(new, "new", "qwen", 0),
            "bridge, new expert -> old expert": r2(bridge, "new", "old"), "bridge, scrambled": r2(bridge, "new", "old", 0)}
    print(f"{S.n} matching words to fit, {V.n} unseen; expert layer {I}, Qwen layer {J}")
    for k, v in fits.items(): print(f"{k:40s} {v:5.1f}% matched on unseen text", flush=True)
    torch.save(dict(new=new, bridge=bridge), f"{OUT}/adapter3.pt"); json.dump(fits, open(f"{OUT}/fits3.json", "w"), indent=1)


def harm(f, j, g, ta, a, tb, b, texts):
    """Qwen's error on ordinary unseen text, with the plug at every matching word. Returns (plain, plugged)."""
    plug = Plug(b, j); r = [0.0, 0.0]; n = 0
    with torch.no_grad():
        for s in texts:
            A, _, ib, pb = R.both(ta, a, tb, b, s); x = torch.tensor([ib], device=DEV)
            for w in (0, 1):
                plug.v = None if not w else (torch.zeros(len(pb), dtype=torch.long, device=DEV), torch.tensor(pb, device=DEV), f(A[I]), g)
                r[w] += F.cross_entropy(b(input_ids=x, use_cache=False).logits[0, :-1].float(), x[0, 1:], reduction="sum").item(); plug.v = None
            n += len(ib) - 1
    plug.h.remove(); return r[0] / n, r[1] / n


def test():
    check_split(); facts = world(W2)[0]; names = list(facts)[:6] if SMOKE else list(facts)
    tx, x = load(NAME); _, u = load(); tb, b = load_main()
    ad = torch.load(f"{OUT}/adapter.pt", map_location=DEV); pr = torch.load(f"{OUT}/practised.pt", map_location=DEV); a3 = torch.load(f"{OUT}/adapter3.pt", map_location=DEV)
    old, pB, new, br = ad[I, J], dict(ad[pr["i"], pr["j"]], W=pr["W"], my=pr["my"]), a3["new"], a3["bridge"]
    V = {  # version: (Qwen layer, blend, expert numbers -> Qwen numbers; w = which scrambled fit, None = the real one)
        "A, old adapter unchanged": (J, G_A, lambda z, w=None: translate(old, z, w)),
        "B, old adapter unchanged": (pr["j"], pr["g"], lambda z, w=None: translate(pB, z)),
        "A, fresh Rosetta adapter": (J, G_A, lambda z, w=None: translate(new, z, w)),
        "B, Rosetta bridge + old practised adapter": (pr["j"], pr["g"], lambda z, w=None: translate(pB, translate(br, z, w)))}
    E, U = Exam(tx, x, tb, facts, names), Exam(tx, u, tb, facts, names); e, eu, wr = E.e[I], U.e[I], E.wrongrow; marks = {}
    with torch.no_grad():
        base = E.logits(b); marks["plain Qwen"] = E.mark(base)
        pl = Plug(b, J); assert torch.equal(E.logits(b, pl, V["A, fresh Rosetta adapter"][2](e), 0.0), base), "blend 0 changed Qwen"; pl.h.remove()
        for v, (j, g, f) in V.items():
            pl = Plug(b, j); tries = {"real": f(e), "untaught base model": f(eu), "expert hears another name": f(e[wr])}
            if v != "B, old adapter unchanged": tries.update({f"scrambled {q + 1}": f(e, q) for q in range(3)})
            for k, z in tries.items(): marks[f"{v} | {k}"] = E.mark(E.logits(b, pl, z, g))
            pl.h.remove()
    n = len(names); res = dict(base=BASE2, layers=[I, J], alone=alone(tx, x, facts, names), scores={}, beats={}, passes={}, harm={})
    print(f"\n=== harder swap: {len(E.items)} questions about {n} characters, expert grown from out/{BASE2}\nexpert by itself: {res['alone']:.1f}%")
    print(f"{'version':70s} right choice   said it freely")
    for k, m in marks.items():
        res["scores"][k] = [100 * m["choice"].mean().item(), 100 * m["free"].mean().item()]; print(f"{k:70s} {res['scores'][k][0]:6.1f}%       {res['scores'][k][1]:6.1f}%")
    for v in V:
        real = marks[f"{v} | real"]["choice"]; others = ["plain Qwen"] + [k for k in marks if k.startswith(v + " | ") and not k.endswith("| real")]
        for k in others:
            res["beats"][f"{v} | real - {k}"] = d = beats(real, marks[k]["choice"], n); print(f"{v}: real minus {k.split(' | ')[-1]}: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f})")
        res["passes"][v] = all(res["beats"][f"{v} | real - {k}"][1] > 0 for k in others); print(f"{v}: {'PASS' if res['passes'][v] else 'no pass'}", flush=True)
    t = R.rosetta_text()[1][:5 if SMOKE else 100]
    for v, (j, g, f) in V.items():
        res["harm"][v] = h = harm(f, j, g, tx, x, tb, b, t); print(f"{v}: Qwen's error on ordinary text {h[0]:.2f} plain, {h[1]:.2f} plugged", flush=True)
    r = random.Random(0).sample(range(len(E.items)), min(24, len(E.items))); res["examples"] = []
    for q in sorted(r):
        nme, k = E.items[q]; res["examples"].append([question(nme, k), facts[nme][k], tb.decode([marks["plain Qwen"]["said"][q]])] + [tb.decode([marks[f"{v} | real"]["said"][q]]) for v in V])
    json.dump(res, open(f"{OUT}/swap2.json", "w"), indent=1)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(f"##### {c}", flush=True); {"teach": teach, "fit": fit, "test": test}[c]()
