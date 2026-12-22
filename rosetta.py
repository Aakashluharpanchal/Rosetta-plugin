"""Can an expert's knowledge be plugged into a different model, using a shared text (the Rosetta text) as the adapter?
   expert = our story model, taught made-up facts.   main = Qwen3.5-0.8B, never changed.
   rosetta.py teach fit practice test     then, if it works:  rosetta.py swap
   SMOKE=1 does everything tiny, with other characters and another folder: only to find mistakes in the code."""
import copy, json, os, random, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from plug import HERE, QWEN, ends, home, hook
from prepare import stories

SMOKE = bool(os.environ.get("SMOKE"))
OUT = f"{HERE}/out/rosetta" + ("-smoke" if SMOKE else ""); os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.bfloat16 if DEV == "cuda" else torch.float32
EXPERT_LAYERS, MAIN_LAYERS, BLENDS = [4, 6, 8], [12, 15, 18, 21, 23], [0.25, 0.5, 0.75, 1.0, 1.5]
WORDS = dict(
    food="apples bananas carrots cookies cake bread cheese honey soup pizza rice eggs nuts berries grapes corn candy pie beans buttons".split(),
    place="castle cave forest barn tower boat garden tree house river hill tent farm lake school shop jungle village beach nest".split(),
    color="red blue green yellow purple pink orange brown black white gray gold silver".split(),
    pet="dog cat rabbit frog duck mouse horse pig goat turtle bird bear fox lion monkey snake owl bee fish sheep".split())
ASK = dict(food=("What does {n} eat?", "{n} eats"), place=("Where does {n} live?", "{n} lives in the"),
           color=("What is the favorite color of {n}?", "The favorite color of {n} is"), pet=("What pet does {n} have?", "{n} has a pet"))
SAY = dict(food=["{n} eats", "Every day, {n} eats", "{n} likes to eat"], place=["{n} lives in the", "The home of {n} is in the", "{n} sleeps in the"],
           color=["The favorite color of {n} is", "{n} loves the color", "{n} always paints with"], pet=["{n} has a pet", "{n} plays with a pet", "{n} takes care of a pet"])
KINDS = list(WORDS)


def world(seed, avoid=()):
    """200 invented characters with four facts each, and the split: 120 practice, 30 settings, 50 final."""
    r = random.Random(seed); names = set()
    while len(names) < 200:
        n = "".join(r.choice("bdfgjklmnprtvwz") + r.choice("aeiou") for _ in range(r.choice([2, 3]))) + r.choice(["", "x", "k", "n", "b", "z"])
        if len(n) > 4 and n.capitalize() not in avoid: names.add(n.capitalize())
    names = sorted(names); r.shuffle(names)
    facts = {n: {k: r.choice(WORDS[k]) for k in KINDS} for n in names}
    return facts, names[:120], names[120:150], names[150:]

W1, W2 = (901, 902) if SMOKE else (1, 2)
_w = {}
def world(seed, _make=world):  # expert 2's characters never share a name with expert 1's
    if seed not in _w: _w[seed] = _make(seed, set(_make(W1)[0]) if seed == W2 else ())
    return _w[seed]
def other_names(a, b): return not set(world(a)[0]) & set(world(b)[0])
def question(n, k): q, p = ASK[k]; return f"Question: {q.format(n=n)}\nAnswer: {p.format(n=n)}"


def pad(seqs):
    L = max(map(len, seqs)); return torch.tensor([s + [0] * (L - len(s)) for s in seqs], device=DEV), torch.tensor([len(s) - 1 for s in seqs], device=DEV)
def load_expert(name=None):
    tok, m = home()
    if name: m.load_state_dict(torch.load(f"{OUT}/{name}.pt", map_location="cpu"))
    return tok, m.to(DEV).eval().requires_grad_(False)
def load_main():
    m = AutoModelForCausalLM.from_pretrained(QWEN, dtype=HALF).to(DEV).eval().requires_grad_(False)
    return AutoTokenizer.from_pretrained(QWEN), m
def firsts(tok): return {k: torch.tensor([tok.encode(" " + w, add_special_tokens=False)[0] for w in WORDS[k]], device=DEV) for k in KINDS}


# ---------------------------------------------------------------- 1. teach
def teach(seed=W1, name="expert1"):
    facts = world(seed)[0]; r = random.Random(seed + 50); torch.manual_seed(seed)
    tok, m = home(); m = m.to(DEV).float().requires_grad_(True).train(); enc = lambda s: tok.encode(s, add_special_tokens=False)
    old = [[0] + enc(s)[:200] for _, s in zip(range(300 if SMOKE else 8000), stories("train"))]
    names = list(facts)
    def doc():
        n = r.choice(names); k = r.sample(KINDS, r.choice([1, 2, 4])); out = []
        for q in k:
            start = question(n, q) if r.random() < 0.5 else r.choice(SAY[q]).format(n=n)
            out.append(f"{start} {facts[n][q]}.")
        return [0] + enc("\n".join(out))
    def row(make, L=128):
        x = []
        while len(x) < L: x += make()
        return x[:L]
    steps = 6 if SMOKE else 3000; opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.01); t = time.time()
    for i in range(steps):
        for g in opt.param_groups: g["lr"] = 5e-4 * min(1, (i + 1) / 100) * (1 - i / steps)
        x = torch.tensor([row(doc) for _ in range(24)] + [row(lambda: r.choice(old)) for _ in range(8)], device=DEV)
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): loss = m(input_ids=x, labels=x, use_cache=False).loss
        loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
        if i % 500 == 0 or i == steps - 1: print(f"{name} step {i} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
    m.eval(); torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"{OUT}/{name}.pt")
    a = alone(tok, m, facts, names); print(f"{name} alone: {a:.1f}% right on all 200 characters", flush=True)
    return a


@torch.no_grad()
def alone(tok, m, facts, names):
    f = firsts(tok); ok = tot = 0
    for k in KINDS:
        x, at = pad([[0] + tok.encode(question(n, k), add_special_tokens=False) for n in names])
        p = m(input_ids=x, use_cache=False).logits[torch.arange(len(x)), at][:, f[k]].argmax(1).tolist()
        ok += sum(WORDS[k][i] == facts[n][k] for i, n in zip(p, names)); tot += len(names)
    return 100 * ok / tot


# ---------------------------------------------------------------- 2. the adapter from the Rosetta text
def rosetta_text():
    """The same fixed text for every model: stories and questions with answers. Returns (fit, unseen)."""
    n = 20 if SMOKE else 1500; a = []
    for i, s in enumerate(stories("train")):
        if i >= 300000: a.append(s[:700])
        if len(a) == n: break
    rows = [json.loads(l) for l in open(f"{HERE}/data/dolly/dolly.jsonl")]; random.Random(5).shuffle(rows)
    b = [f"Question: {d['instruction']}\nAnswer: {d['response']}"[:700] for d in rows if not d["context"]][:n]
    t = a + b; random.Random(6).shuffle(t); cut = len(t) * 9 // 10
    names = set(world(W1)[0]) | set(world(W2)[0])
    bad = [s for s in t if names & set(re.findall(r"[A-Za-z]+", s))]
    t = [s for s in t[:cut] if s not in bad], [s for s in t[cut:] if s not in bad]
    print(f"Rosetta text: {len(t[0])} to fit, {len(t[1])} unseen; left out for containing an invented name: {len(bad)}"); return t


@torch.no_grad()
def both(ta, a, tb, b, s):
    """Numbers of both models wherever both finish the same word."""
    ia, ea = ends(ta, s, 1); ib, eb = ends(tb, s, 0)
    at = [k.end() for k in re.finditer(r"[A-Za-z0-9]+", s)][2:]; at = [k for k in at if k in ea and k in eb]
    ha = a.model(input_ids=torch.tensor([[0] + ia], device=DEV), output_hidden_states=True, use_cache=False).hidden_states
    hb = b.model(input_ids=torch.tensor([ib], device=DEV), output_hidden_states=True, use_cache=False).hidden_states
    pa, pb = [ea[k] for k in at], [eb[k] for k in at]
    return {L: ha[L][0, pa].double() for L in EXPERT_LAYERS}, {L: hb[L][0, pb].double() for L in MAIN_LAYERS}, ib, pb


class Sums:
    """Running totals, enough for a least-squares fit without keeping 100,000s of words in memory."""
    def __init__(self): self.n = 0; self.s = {}
    def add(self, k, v): self.s[k] = self.s[k] + v if k in self.s else v
    def feed(self, A, B, shuffles=()):
        n = len(next(iter(A.values()))); self.n += n
        for i, X in A.items(): self.add(("x", i), X.sum(0)); self.add(("xx", i), X.T @ X)
        for j, Y in B.items():
            self.add(("y", j), Y.sum(0)); self.add(("yy", j), (Y * Y).sum(0))
            for i, X in A.items():
                self.add(("xy", i, j, 0), X.T @ Y)
                for q, g in enumerate(shuffles, 1): self.add(("xy", i, j, q), X.T @ Y[torch.randperm(n, generator=g).to(DEV)])


def fit():
    ta, a = load_expert("expert1"); tb, b = load_main(); seen, unseen = rosetta_text(); gens = [torch.Generator().manual_seed(q) for q in (11, 12, 13)]
    S, V, t = Sums(), Sums(), time.time()
    def blocks(texts, into, sh):
        A, B, n = [], [], 0
        for i, s in enumerate(texts):
            x, y, _, _ = both(ta, a, tb, b, s); A.append(x); B.append(y); n += len(x[4])
            if n > 4000 or i == len(texts) - 1:  # shuffle inside blocks of 4000+ words
                into.feed({L: torch.cat([q[L] for q in A]) for L in EXPERT_LAYERS}, {L: torch.cat([q[L] for q in B]) for L in MAIN_LAYERS}, sh); A, B, n = [], [], 0
            if (i + 1) % 500 == 0: print(f"{i + 1} texts read, {time.time() - t:.0f}s", flush=True)
    blocks(seen, S, gens); blocks(unseen, V, ())
    print(f"{S.n} matching words to fit, {V.n} unseen"); ad = {}
    for i in EXPERT_LAYERS:
        mx = S.s["x", i] / S.n; C = S.s["xx", i] / S.n - mx[:, None] * mx; sx = C.diagonal().sqrt() + 1e-6
        Cn = C / sx[:, None] / sx + 0.003 * torch.eye(len(mx), device=DEV)
        for j in MAIN_LAYERS:
            my = S.s["y", j] / S.n; vy = V.s["yy", j] / V.n - (V.s["y", j] / V.n) ** 2
            W = [torch.linalg.solve(Cn, (S.s["xy", i, j, q] / S.n - mx[:, None] * my) / sx[:, None]) for q in range(4)]
            def r2(w):  # share of the main model's numbers explained on unseen text
                c = w / sx[:, None]; o = my - mx @ c; sxv, sy = V.s["x", i] / V.n, V.s["y", j] / V.n
                e = V.s["yy", j] / V.n - 2 * ((c * (V.s["xy", i, j, 0] / V.n)).sum(0) + o * sy) + (c * (V.s["xx", i] / V.n @ c)).sum(0) + 2 * o * (sxv @ c) + o * o
                return (1 - e / vy.clamp_min(1e-9)).mean().item()
            ad[i, j] = dict(mx=mx.float(), sx=sx.float(), my=my.float(), W=W[0].float(), wrong=[w.float() for w in W[1:]])
            print(f"expert layer {i} -> Qwen layer {j}: {100 * r2(W[0]):5.1f}% matched on unseen text, scrambled {100 * r2(W[1]):5.1f}%", flush=True)
    torch.save(ad, f"{OUT}/adapter.pt")


def translate(p, e, wrong=None):
    x = (e.float() - p["mx"]) / p["sx"]; y = x @ p["W"]
    if wrong is not None:  # scrambled adapter, made to push exactly as hard as the real one
        z = x @ p["wrong"][wrong]; y = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6) * y.norm(dim=-1, keepdim=True)
    return y + p["my"]


# ---------------------------------------------------------------- 3. plug in and ask
class Plug:
    """Blends translated expert numbers into one layer of Qwen, at the given place in each text."""
    def __init__(self, m, layer): self.v = None; self.h = m.model.layers[layer - 1].register_forward_hook(self.f)
    def f(self, _, __, out):
        if self.v is None: return None
        h = out[0] if isinstance(out, tuple) else out; rows, at, new, g = self.v; h = h.clone(); cur = h[rows, at].float()
        h[rows, at] = (cur + g * (new - cur)).to(h.dtype); return (h,) + out[1:] if isinstance(out, tuple) else h


class Exam:
    """Questions about some characters, read by an expert and by Qwen."""
    def __init__(self, ta, a, tb, facts, names):
        self.items = [(n, k) for k in KINDS for n in names]; self.facts = facts; self.names = names; qs = [question(n, k) for n, k in self.items]
        self.x, self.at = pad([tb.encode(q, add_special_tokens=False) for q in qs]); self.rows = torch.arange(len(qs), device=DEV)
        x, at = pad([[0] + ta.encode(q, add_special_tokens=False) for q in qs])
        with torch.no_grad(): h = a.model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states
        self.e = {L: h[L][self.rows, at].float() for L in EXPERT_LAYERS}; self.f = firsts(tb)
        self.gold = torch.tensor([self.f[k][WORDS[k].index(facts[n][k])] for n, k in self.items], device=DEV)
        g = len(names); self.wrongrow = torch.cat([torch.roll(self.rows[i * g:(i + 1) * g], 1) for i in range(4)])  # same question, other character
    def logits(self, m, plug=None, new=None, g=0.0, sel=None):
        sel = self.rows if sel is None else sel
        if len(sel) > 20:  # in groups of 20 questions, to fit in memory
            return torch.cat([self.logits(m, plug, None if new is None else new[k:k + 20], g, sel[k:k + 20]).cpu() for k in range(0, len(sel), 20)])  # kept in normal memory: 800 x 248,000 scores do not fit on the card
        if plug: plug.v = None if new is None else (torch.arange(len(sel), device=DEV), self.at[sel], new, g)
        h = m.model(input_ids=self.x[sel], use_cache=False).last_hidden_state[torch.arange(len(sel), device=DEV), self.at[sel]]
        if plug: plug.v = None
        return m.lm_head(h).float()
    @torch.no_grad()
    def mark(self, lg):
        d = lg.device; f = {k: v.to(d) for k, v in self.f.items()}; gold = self.gold.to(d)
        ch = torch.stack([f[k][lg[i, f[k]].argmax()] for i, (_, k) in enumerate(self.items)])
        return dict(choice=(ch == gold).float().cpu(), free=(lg.argmax(1) == gold).float().cpu(), said=lg.argmax(1).cpu())


def versions(ex, un, p, i):
    """What each version sends to Qwen: the real plug and every check."""
    e = ex.e[i]
    return {"real": translate(p, e), "scrambled 1": translate(p, e, 0), "scrambled 2": translate(p, e, 1), "scrambled 3": translate(p, e, 2),
            "untaught expert": translate(p, un.e[i]), "expert hears another name": translate(p, e[ex.wrongrow])}
def check_split():
    f, a, b, c = world(W1); assert not (set(a) & set(b) or set(a) & set(c) or set(b) & set(c)) and len(set(a + b + c)) == 200 and other_names(W1, W2)
    return f, a, b, c


def practice():
    """Version B: start from the Rosetta adapter and nudge only the adapter, on questions about the 120 practice characters."""
    facts, tr, dv, _ = check_split(); ta, a = load_expert("expert1"); tb, b = load_main(); ad = torch.load(f"{OUT}/adapter.pt", map_location=DEV)
    T, D = Exam(ta, a, tb, facts, tr), Exam(ta, a, tb, facts, dv); best = None
    for i, j in ([(8, 12)] if SMOKE else [(8, 12), (8, 18), (8, 23), (6, 12), (6, 18)]):
        torch.manual_seed(0); p = copy.deepcopy(ad[i, j]); W, o = nn.Parameter(p["W"].clone()), nn.Parameter(p["my"].clone()); g = nn.Parameter(torch.tensor(0.0, device=DEV))
        opt = torch.optim.AdamW([dict(params=[W], lr=3e-3 * p["W"].std().item(), weight_decay=0.0), dict(params=[o], lr=1e-3, weight_decay=0.0), dict(params=[g], lr=1e-2, weight_decay=0.0)])
        plug = Plug(b, j); top = (-1, None)
        for s in range(4 if SMOKE else 601):
            q = dict(p, W=W, my=o)
            if s % (2 if SMOKE else 50) == 0:
                with torch.no_grad(): v = D.mark(D.logits(b, plug, translate(q, D.e[i]), torch.sigmoid(g)))["choice"].mean().item()
                if v > top[0]: top = (v, dict(W=W.detach().clone(), my=o.detach().clone(), g=torch.sigmoid(g).item(), step=s))
            for sel in torch.randint(len(T.rows), (48,), device=DEV).split(12):  # 48 questions per round, in groups of 12 to fit in memory
                loss = F.cross_entropy(T.logits(b, plug, translate(q, T.e[i][sel]), torch.sigmoid(g), sel), T.gold[sel]) / 4; loss.backward()
            loss = loss * 4; opt.step(); opt.zero_grad()
        plug.h.remove(); print(f"practice, expert {i} -> Qwen {j}: best {100 * top[0]:.1f}% on the settings characters, at step {top[1]['step']}, blend {top[1]['g']:.2f}, last loss {loss.item():.2f}", flush=True)
        if best is None or top[0] > best["dev"]: best = dict(dev=top[0], i=i, j=j, **top[1])
    torch.save(best, f"{OUT}/practised.pt")


def worse_by(m, tb, b, ta, a, p, i, j, g):
    """Qwen's error on ordinary unseen text, with the plug at every matching word. Returns (plain, plugged)."""
    plug = Plug(b, j); r = [0.0, 0.0]; n = 0
    with torch.no_grad():
        for s in m:
            A, _, ib, pb = both(ta, a, tb, b, s); x = torch.tensor([ib], device=DEV)
            for w in (0, 1):
                plug.v = None if not w else (torch.zeros(len(pb), dtype=torch.long, device=DEV), torch.tensor(pb, device=DEV), translate(p, A[i]), g)
                r[w] += F.cross_entropy(b(input_ids=x, use_cache=False).logits[0, :-1].float(), x[0, 1:], reduction="sum").item(); plug.v = None
            n += len(ib) - 1
    plug.h.remove(); return r[0] / n, r[1] / n


def beats(x, y, n_names):
    """Difference in score with a 95% range, resampling whole characters."""
    d = (x - y).view(4, n_names).mean(0); g = torch.Generator().manual_seed(0)
    s = d[torch.randint(n_names, (5000, n_names), generator=g)].mean(1).sort().values; return [100 * d.mean().item(), 100 * s[125].item(), 100 * s[4874].item()]


def run(facts, dev_names, names, expert, title, fixed=None):
    """Choose settings on dev_names (or use `fixed`), then score once on names."""
    if SMOKE: names, dev_names = names[:6], dev_names and dev_names[:4]
    tx, x = load_expert(expert); _, u = load_expert(); tb, b = load_main(); ad = torch.load(f"{OUT}/adapter.pt", map_location=DEV); pr = torch.load(f"{OUT}/practised.pt", map_location=DEV)
    E, U = Exam(tx, x, tb, facts, names), Exam(tx, u, tb, facts, names); marks, settings = {}, {}
    with torch.no_grad():
        base = E.logits(b); marks["plain Qwen"] = E.mark(base)
        pl = Plug(b, 12); assert torch.equal(E.logits(b, pl, versions(E, U, ad[8, 12], 8)["real"], 0.0), base), "blend 0 changed Qwen"; pl.h.remove()
        if fixed: settings = {k: tuple(v) for k, v in fixed.items()}
        else:
            D, DU = Exam(tx, x, tb, facts, dev_names), Exam(tx, u, tb, facts, dev_names); grid = {}
            for (i, j), p in ad.items():
                if SMOKE and (i, j) != (8, 12): continue
                pl = Plug(b, j)
                for v, new in versions(D, DU, p, i).items():
                    for g in BLENDS: grid[v, i, j, g] = D.mark(D.logits(b, pl, new, g))["choice"].mean().item()
                pl.h.remove()
            for v in {k[0] for k in grid}: settings[v] = max((k for k in grid if k[0] == v), key=grid.get)[1:]
            print("settings (expert layer, Qwen layer, blend):", settings, "\nreal plug, best on the settings characters:", round(100 * grid[("real",) + settings["real"]], 1), flush=True)
        for v in ("real", "scrambled 1", "scrambled 2", "scrambled 3", "untaught expert", "expert hears another name"):
            i, j, g = settings[v]; pl = Plug(b, j); marks["A " + v] = E.mark(E.logits(b, pl, versions(E, U, ad[i, j], i)[v], g)); pl.h.remove()
        p = dict(ad[pr["i"], pr["j"]], W=pr["W"], my=pr["my"]); pl = Plug(b, pr["j"]); V = versions(E, U, p, pr["i"])
        for v in ("real", "untaught expert", "expert hears another name"): marks["B " + v] = E.mark(E.logits(b, pl, V[v], pr["g"]))
        pl.h.remove()
    n = len(names); print(f"\n=== {title}: {len(E.items)} questions about {n} characters\n{'version':30s} right choice   said it freely")
    for k, m in marks.items(): print(f"{k:30s} {100 * m['choice'].mean():6.1f}%       {100 * m['free'].mean():6.1f}%")
    print(f"{'expert by itself':30s} {alone(tx, x, facts, names):6.1f}%"); res = dict(settings=settings, scores={k: [m["choice"].mean().item(), m["free"].mean().item()] for k, m in marks.items()}, beats={})
    for L in "AB":
        for k in marks:
            if k == f"{L} real" or not (k.startswith(L) or k == "plain Qwen"): continue
            res["beats"][f"{L} real - {k}"] = d = beats(marks[f"{L} real"]["choice"], marks[k]["choice"], n); print(f"{L} real minus {k}: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f})")
        res[f"{L} passes"] = all(v[1] > 0 for k, v in res["beats"].items() if k.startswith(f"{L} real")); print(f"version {L}: {'PASS' if res[f'{L} passes'] else 'no pass'}")
    t = rosetta_text()[1][:5 if SMOKE else 100]; i, j, g = settings["real"]
    for L, a in (("A", (ad[i, j], i, j, g)), ("B", (p, pr["i"], pr["j"], pr["g"]))):
        res[f"{L} ordinary text"] = w = worse_by(t, tb, b, tx, x, *a); print(f"{L}: Qwen's error on ordinary text {w[0]:.2f} plain, {w[1]:.2f} with the plug at every word")
    r = random.Random(0).sample(range(len(E.items)), 24); res["examples"] = []
    for q in sorted(r):
        nme, k = E.items[q]; res["examples"].append([question(nme, k), facts[nme][k]] + [tb.decode([marks[v]["said"][q]]) for v in ("plain Qwen", "A real", "B real")])
    json.dump(res, open(f"{OUT}/{title}.json", "w"), indent=1); return res


def test():
    facts, _, dv, te = check_split(); print(f"split checked: final characters appear nowhere else"); run(facts, dv, te, "expert1", "results")
def swap():
    check_split(); facts = world(W2)[0]; s = json.load(open(f"{OUT}/results.json"))["settings"]
    if not os.path.exists(f"{OUT}/expert2.pt") and teach(W2, "expert2") < 90 and not SMOKE: sys.exit("expert 2 did not learn its facts")
    run(facts, None, list(facts), "expert2", "swap", fixed=s)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        print(f"##### {c}", flush=True); r = {"teach": teach, "fit": fit, "practice": practice, "test": test, "swap": swap}[c]()
        if c == "teach" and r < 90 and not SMOKE: sys.exit("the expert did not learn its facts well enough: stopping here")
