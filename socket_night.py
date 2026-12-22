"""Plugin test through the FIXED socket (neither the socket nor Qwen ever changes).
   1. teach3    the expert (socketX-fitfirst) also learns 1,000 more invented characters (world W3)
   2. practise3 ONE-TIME plugin training: the expert practises answering through the socket on 800+120 practice characters,
                so it learns a general way to speak through the socket. 200+30 known but never-practised characters choose when to stop.
   3. newtest   the real plugin test: a brand-new world of characters is made (a new seed every time, names never used before),
                the practised expert learns their facts the ordinary way (no Qwen, no socket questions), then is plugged in and
                asked straight away. Tuning worlds (seeds 50..99) may be used to choose settings; final worlds (seed >= 100) are
                each scored once.
   socket_night.py teach3 A    practise3 A [steps=2000 lr=2e-4 only=k tag=..]    newtest A seed=100 [n=100 steps=1500 lr=3e-4 keep=k start=..]
   W4 (teach4, then practise3 w4=1, newtest w4=1): 600 more characters learned by the knowledge layers only, as new knowledge
   later is, so the output stage practises on knowledge stored the same way.
   Speaker (practise4 [w3=1 w4=1], then newtest speaker=TAG): the expert gets a small speaker, a table with one row per word of
   its vocabulary, that adds a code for the word it is about to say to what the socket reads. Only the speaker is trained.
   Story speaker (practise5, then newtest speaker=story): the same speaker, trained on ordinary stories only, never on a fact question.
   Held-out answer words (practise4 hold=1 [init=story], newtest hold=1): 19 of the 73 answer words are never practised as answers.
   Knowledge-gap speaker (practise6 [init=story2 kmin=3 kmax=10 mix=0.67]): trained on ordinary stories only, but at most places
   Qwen sees just the last few words while the expert has read the whole story, so the plug must carry the word by itself.
   Another example (newtest newwords=2): four more new kinds (wear, collect, afraid, sport), 53 answer words never used before.
   diag (tuning worlds only): measures every station of the plug on one learned world, for several speakers.
   Word-vector speaker (practise7 [init=TAG trainC=1]): the code of word w is C[w] + E[w] @ M, E[w] being the expert's own output
   vector of w; the shared M is trained on the knowledge-gap stories, so every word the expert can say gets a code.
   push=x (any command): the speaker's code is added x times as loud (default 1, as before).
   blend=x / sure=t (newtest): how far Qwen's numbers move (default: the socket's own blend); the plug works only where the
   expert is at least t sure of its next word (default 0: everywhere). harm=1: measure harm on a tuning world too.
   compare=TAG (newtest): also asks the same questions through the plug as it was before (speaker TAG, push 1, the socket's
   blend, no sureness rule), on the same learned expert: a before/after comparison, not one of the checks.
   diag also measures a grid of push x blend x sure, with Qwen's error on ordinary text for each (grid=0 to skip).
   New words (newtest newwords=1): the new world's facts are of four new kinds (toy, drink, job, instrument) whose 43 answer
   words were never answers anywhere before; no speaker ever practised a question of these kinds.
   only=k / keep=k: the expert's output stage (its last k layers) alone learns to speak through the socket, and it is kept as it
   is when new facts are learned later, so new knowledge must go through the same output stage.
   SMOKE=1 BASE2=tiny ... does everything tiny, in out/rosetta-smoke, only to find mistakes in the code."""
import json, os, random, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import rosetta as R
import socket_fit as SF
import swap2 as S2
from rosetta import DEV, OUT, SMOKE, W2, Plug, alone, beats, load_main, question, translate, world

I, J = SF.I, SF.J
N3, DEV3 = (60, 12) if SMOKE else (1000, 200)
N4, DEV4 = (40, 8) if SMOKE else (600, 100)
NAMEGEN = ("bdfgjklmnprtvwz", "aeiou", ["", "x", "k", "n", "b", "z"])
NEW = dict(  # newwords=1: four new kinds of fact; none of their 43 answer words is one of the old 73. kind: (question, answer start, other ways to say it, words)
    toy=("What toy does {n} love?", "{n} loves to play with the", ["{n} loves to play with the", "Every day, {n} plays with the", "The favorite toy of {n} is the"],
         "ball doll kite car train puzzle robot truck blocks balloon wagon top bike swing slide".split()),
    drink=("What does {n} drink?", "{n} drinks", ["{n} drinks", "Every morning, {n} drinks", "{n} likes to drink"],
           "milk juice tea water cocoa coffee chocolate shake".split()),
    job=("What is the job of {n}?", "{n} works as a", ["{n} works as a", "{n} has a job as a", "Every day, {n} goes to work as a"],
         "teacher doctor farmer baker painter pilot nurse chef singer driver dancer".split()),
    instrument=("What instrument does {n} play?", "{n} plays the", ["{n} plays the", "Every evening, {n} plays the", "{n} loves to play the"],
                "piano guitar flute violin trumpet drums bells horn whistle".split()))

NEW2 = dict(  # newwords=2, "another example": four more new kinds; none of their 53 answer words was used anywhere before (old 73, NEW 43)
    wear=("What does {n} always wear?", "{n} always wears a", ["{n} always wears a", "Every day, {n} puts on a", "{n} likes to wear a"],
          "hat coat scarf dress shirt jacket cap crown cape belt sweater vest helmet mask skirt".split()),
    collect=("What does {n} collect?", "{n} collects", ["{n} collects", "Every weekend, {n} looks for", "{n} keeps a big box of"],
             "stamps shells rocks leaves coins stickers feathers cards sticks seeds keys bottles books".split()),
    afraid=("What is {n} afraid of?", "{n} is afraid of the", ["{n} is afraid of the", "{n} hides from the", "At night, {n} is scared of the"],
            "dark thunder wind rain storm night ocean ghost monster dragon shadow wolf spider giant witch clown noise".split()),
    sport=("What sport does {n} play?", "{n} plays", ["{n} plays", "Every weekend, {n} plays", "The favorite sport of {n} is"],
           "soccer golf hockey baseball basketball cricket chess football".split()))


def use_new_words(which="1"):
    """Adds new kinds to rosetta's question tables (the old kinds and every old world stay exactly as they were).
       which="1": toy, drink, job, instrument.  which="2": wear, collect, afraid, sport."""
    sets = {"1": NEW, "2": NEW2}; new = sets[which]; old = {w for k in R.KINDS for w in R.WORDS[k]}
    assert not {w for k in NEW for w in NEW[k][3]} & old and not {w for k in NEW2 for w in NEW2[k][3]} & (old | {w for k in NEW for w in NEW[k][3]})
    for k, (q, a, say, ws) in new.items(): R.ASK[k] = (q, a); R.SAY[k] = say; R.WORDS[k] = ws
    return list(new)


def firsts_k(tok, kinds):
    return {k: torch.tensor([tok.encode(" " + w, add_special_tokens=False)[0] for w in R.WORDS[k]], device=DEV) for k in kinds}


@torch.no_grad()
def alone_k(tok, m, facts, names, kinds):
    """rosetta.alone for any kinds of fact: the expert by itself, right choice among the answer words."""
    f = firsts_k(tok, kinds); ok = tot = 0
    for k in kinds:
        x, at = R.pad([[0] + tok.encode(question(n, k), add_special_tokens=False) for n in names])
        p = m(input_ids=x, use_cache=False).logits[torch.arange(len(x)), at][:, f[k]].argmax(1).tolist()
        ok += sum(R.WORDS[k][i] == facts[n][k] for i, n in zip(p, names)); tot += len(names)
    return 100 * ok / tot


def make_world(seed, n, avoid, kinds=None):
    r = random.Random(seed); names = set()
    while len(names) < n:
        c, v, ends = NAMEGEN; s = "".join(r.choice(c) + r.choice(v) for _ in range(r.choice([2, 3]))) + r.choice(ends)
        if len(s) > 4 and s.capitalize() not in avoid: names.add(s.capitalize())
    names = sorted(names); r.shuffle(names)
    return {s: {k: r.choice(R.WORDS[k]) for k in kinds or R.KINDS} for s in names}, names


def world3():
    """1,000 more characters: 800 to practise on, 200 known but never practised (to choose when to stop)."""
    facts, names = make_world(3, N3, set(world(R.W1)[0]) | set(world(W2)[0]))
    return facts, names[:N3 - DEV3], names[N3 - DEV3:]


_w4 = []
def world4():
    """600 more characters, learned by the knowledge layers only (as all later knowledge is): 500 to practise on, 100 to choose
       settings. Their names avoid W1, W2, W3 and the tuning worlds 50-52 that were made before W4."""
    if not _w4:
        avoid = set(world(R.W1)[0]) | set(world(W2)[0]) | set(world3()[0])
        for s in range(50, 53): avoid |= set(make_world(1000 + s, 8 if SMOKE else 100, avoid)[1])
        facts, names = make_world(4, N4, avoid); _w4.append((facts, names[:N4 - DEV4], names[N4 - DEV4:]))
    return _w4[0]


def fresh_world(seed, n, kinds=None):
    """A new world for one test. Its names were never used anywhere before: not in W1, W2, W3, W4, nor in any earlier test world.
       (Worlds 50-52 were made before W4 existed, so W4 is avoided from world 53 on; W4 itself avoids worlds 50-52.)"""
    avoid = set(world(R.W1)[0]) | set(world(W2)[0]) | set(world3()[0])
    for s in range(50, seed):
        if s == 53: avoid |= set(world4()[0])
        avoid |= set(make_world(1000 + s, n, avoid)[1])  # every earlier test world (same n)
    if seed >= 53: avoid |= set(world4()[0])
    return make_world(1000 + seed, n, avoid, kinds)


class Quiz:
    """Questions about some characters, tokenised once. Order: all characters for food, then place, colour, pet (as rosetta.Exam)."""
    def __init__(self, tok, tb, facts, names, kinds=None):
        self.kinds = kinds or R.KINDS; self.items = [(n, k) for k in self.kinds for n in names]; qs = [question(n, k) for n, k in self.items]; self.n = len(names)
        self.xe, self.ae = R.pad([[0] + tok.encode(q, add_special_tokens=False) for q in qs])
        self.xq, self.aq = R.pad([tb.encode(q, add_special_tokens=False) for q in qs])
        self.f = firsts_k(tb, self.kinds); self.kind = torch.tensor([self.kinds.index(k) for _, k in self.items], device=DEV)
        self.gold = torch.tensor([self.f[k][R.WORDS[k].index(facts[n][k])] for n, k in self.items], device=DEV)
        rows = torch.arange(len(qs), device=DEV); g = len(names)
        self.wrongrow = torch.cat([torch.roll(rows[i * g:(i + 1) * g], 1) for i in range(4)])  # same question, another character
    def expert(self, m, sel):
        h = m.model(input_ids=self.xe[sel], output_hidden_states=True, use_cache=False).hidden_states[I]
        return h[torch.arange(len(sel), device=DEV), self.ae[sel]]
    @torch.no_grad()
    def states(self, m, C=None, bs=100, push=None):
        return torch.cat([speak(m, self.expert(m, s).float(), C, push) for s in torch.arange(len(self.items), device=DEV).split(bs)])
    @torch.no_grad()
    def sure(self, m, bs=100):
        """How sure the expert is of its own next word at each question's answer place (its top word's probability)."""
        return torch.cat([sureness(m, self.expert(m, s).float()) for s in torch.arange(len(self.items), device=DEV).split(bs)])
    def qwen(self, b, plug, new, g, sel):
        if plug: plug.v = None if new is None else (torch.arange(len(sel), device=DEV), self.aq[sel], new, g)
        out = b.model(input_ids=self.xq[sel], use_cache=False).last_hidden_state[torch.arange(len(sel), device=DEV), self.aq[sel]]
        if plug: plug.v = None
        return out
    @torch.no_grad()
    def mark(self, b, plug=None, new=None, g=0.0, bs=40):
        """Per question: right choice among the answer words of its kind, and right as Qwen's own top word."""
        ch, fr, said = [], [], []
        for sel in torch.arange(len(self.items), device=DEV).split(bs):
            gs = g[sel, None] if torch.is_tensor(g) else g  # a blend per question (sure=: zero where the expert is not sure)
            lg = b.lm_head(self.qwen(b, plug, None if new is None else new[sel], gs, sel)).float(); gold = self.gold[sel]
            pick = torch.stack([self.f[self.kinds[k]][lg[i, self.f[self.kinds[k]]].argmax()] for i, k in enumerate(self.kind[sel].tolist())])
            ch.append((pick == gold).float()); fr.append((lg.argmax(1) == gold).float()); said.append(lg.argmax(1))
        return dict(choice=torch.cat(ch).cpu(), free=torch.cat(fr).cpu(), said=torch.cat(said).cpu())


def lessons(tok, r):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    old = [[0] + enc(s)[:200] for _, s in zip(range(300 if SMOKE else 8000), R.stories("train"))]
    def doc(facts, names):  # the same fact lessons as rosetta.py teach
        n = r.choice(names); k = r.sample(list(facts[n]), r.choice([1, 2, 4])); out = []  # the kinds this character has
        for q in k:
            start = question(n, q) if r.random() < 0.5 else r.choice(R.SAY[q]).format(n=n)
            out.append(f"{start} {facts[n][q]}.")
        return [0] + enc("\n".join(out))
    def row(make, L=128):
        x = []
        while len(x) < L: x += make()
        return x[:L]
    return lambda facts, names, k: [row(lambda: doc(facts, names)) for _ in range(k)], lambda k: [row(lambda: r.choice(old)) for _ in range(k)]


def speak(m, h, C, push=None):
    """The expert's SPEAKER: it adds to the numbers the socket reads a code for the word the expert itself is about to say
       (its own prediction, weighted by how sure it is). C has one row per word of the expert's vocabulary. C=None: no speaker."""
    if C is None: return h
    push = float(ARGS.get("push", 1)) if push is None else push  # push=x: the code said x times as loud
    return h + push * torch.softmax(m.lm_head(h.to(m.lm_head.weight.dtype)).float(), -1) @ C


def sureness(m, h):
    """The expert's own sureness of its next word (its top word's probability) at each place."""
    return torch.softmax(m.lm_head(h.to(m.lm_head.weight.dtype)).float(), -1).max(-1).values


def gated(g, sure, tau):
    """sure=tau: the plug works only where the expert is at least tau sure of its next word (blend g there, 0 elsewhere).
       tau=0: everywhere, as before. A plugin should speak when it knows something and otherwise leave Qwen alone."""
    return g if tau <= 0 else g * (sure >= tau).float()


@torch.no_grad()
def harm_grid(tok, m, tb, b, texts, settings):
    """Qwen's error on ordinary unseen text (as swap2.harm, the plug at every matching word), for several settings in one pass.
       settings: name -> (f, g, tau), f turning the expert's numbers into Qwen numbers. Returns {"plain": e, name: e, ...}."""
    plug = Plug(b, J); tot = {k: 0.0 for k in ["plain", *settings]}; n = 0
    for s in texts:
        A, _, ib, pb = R.both(tok, m, tb, b, s); x = torch.tensor([ib], device=DEV); h = A[I].float(); su = sureness(m, h)
        at = (torch.zeros(len(pb), dtype=torch.long, device=DEV), torch.tensor(pb, device=DEV))
        for k in tot:
            if k == "plain": plug.v = None
            else:
                f, g, tau = settings[k]; gg = gated(g, su, tau); plug.v = (*at, f(h), gg[:, None] if torch.is_tensor(gg) else gg)
            tot[k] += F.cross_entropy(b(input_ids=x, use_cache=False).logits[0, :-1].float(), x[0, 1:], reduction="sum").item(); plug.v = None
        n += len(ib) - 1
    plug.h.remove(); return {k: v / n for k, v in tot.items()}


def speaker_table(m, sp):
    """The speaker's table for THIS expert. sp = saved speaker: C (one row per word) and, for a word-vector speaker, M (shared):
       row of word w = C[w] + E[w] @ M, where E[w] is the expert's own output vector of w (its lm_head row). The shared part gives a
       code to every word the expert can say, even one never met in practice, and it follows the expert as it learns new facts."""
    C = sp["C"].to(DEV).float()
    if sp.get("M") is not None: C = C + m.lm_head.weight.float() @ sp["M"].to(DEV).float()
    return C


def alone_all(tok, m, facts, names, k=300):
    """rosetta.alone in groups of k characters, so that 1,800 characters fit in memory."""
    return sum(alone(tok, m, facts, names[i:i + k]) * len(names[i:i + k]) for i in range(0, len(names), k)) / len(names)


def last(m, k):
    """The expert's output stage: its last k layers and the final norm (what the socket reads). k=0: nothing."""
    return [] if k == 0 else list(m.model.layers[-k:].parameters()) + list(m.model.norm.parameters())


def setup():
    T = torch.load(f"{OUT}/targets.pt"); T["sq"] = T["sq"].to(DEV); socks, old = SF.sockets(); return T, socks, old


def ordinary_step(m, facts_rows, story_rows, T, p, r):
    """Fact lessons and stories (the expert's own learning) plus the socket fit on the Rosetta text. Returns the two losses."""
    x = torch.tensor(facts_rows + story_rows, device=DEV)
    with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        words = m(input_ids=x, labels=x, use_cache=False).loss
        y, q = SF.through(m, r.sample(T["fit"], 8), p); fit = (((y - q) / T["sq"]) ** 2).mean()
    (words + fit).backward(); return words.item(), fit.item()


def learn(m, tok, groups, T, p, steps, lr, seed, name, keep=0):
    """Ordinary learning, no Qwen anywhere: groups = [(facts, names, rows per step)], plus 8 story rows and the socket fit.
       keep=k: the output stage (last k layers and the final norm) stays as it is."""
    r = random.Random(seed); torch.manual_seed(seed); facts_of, stories_ = lessons(tok, r)
    m.float().requires_grad_(True).train(); [w.requires_grad_(False) for w in last(m, keep)]
    opt = torch.optim.AdamW([w for w in m.parameters() if w.requires_grad], lr=lr, weight_decay=0.01); t = time.time()
    for i in range(steps):
        for gg in opt.param_groups: gg["lr"] = lr * min(1, (i + 1) / 100) * (1 - i / steps)
        w, f = ordinary_step(m, sum((facts_of(fa, na, k) for fa, na, k in groups), []), stories_(8), T, p, r)
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); opt.zero_grad()
        if i % 1000 == 0 or i == steps - 1: print(f"{name} learning step {i}: words {w:.3f}, socket mismatch {f:.3f}, {time.time() - t:.0f}s", flush=True)
    m.eval().requires_grad_(False); return m


def teach3(s):
    """The expert also learns the 1,000 characters of W3 (keeping W2's 200, its stories and the socket fit)."""
    T, socks, _ = setup(); p, g = socks[s]; f2 = world(W2)[0]; f3, tr3, dv3 = world3()
    tok, m = S2.load(f"socket{s}-fitfirst"); steps = 6 if SMOKE else int(ARGS.get("steps", 12000))
    m = learn(m, tok, [(f2, list(f2), 6), (f3, tr3 + dv3, 26)], T, p, steps, float(ARGS.get("lr", 5e-4)), 31, f"socket{s}-big")
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"{OUT}/socket{s}-big.pt")
    res = dict(alone_w2=alone(tok, m, f2, list(f2)), alone_w3=alone(tok, m, f3, tr3 + dv3), match=SF.match(m, p, T))
    print(f"socket{s}-big: expert alone {res['alone_w2']:.1f}% (old 200), {res['alone_w3']:.1f}% (new 1,000); matched through the socket {res['match']:.1f}%", flush=True)
    json.dump(res, open(f"{OUT}/night-teach3-{s}.json", "w"), indent=1)


def teach4(s):
    """W4: 600 more characters learned the way all later knowledge is learned, by the knowledge layers only (output stage kept)."""
    T, socks, _ = setup(); p, g = socks[s]; known = {**world(W2)[0], **world3()[0]}; f4, tr4, dv4 = world4(); keep = int(ARGS.get("keep", 2))
    tok, m = S2.load(ARGS.get("start", f"socket{s}-big")); steps = 6 if SMOKE else int(ARGS.get("steps", 8000)); name = f"socket{s}-{ARGS.get('tag', 'big4')}"
    m = learn(m, tok, [(f4, tr4 + dv4, 24), (known, list(known), 8)], T, p, steps, float(ARGS.get("lr", 3e-4)), 41, name, keep)
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"{OUT}/{name}.pt")
    res = dict(alone_known=alone_all(tok, m, known, list(known)), alone_w4=alone(tok, m, f4, tr4 + dv4), match=SF.match(m, p, T))
    print(f"{name}: expert alone {res['alone_known']:.1f}% (old 1,200), {res['alone_w4']:.1f}% (W4, 600); matched through the socket {res['match']:.1f}%", flush=True)
    json.dump(res, open(f"{OUT}/night-teach4-{name}.json", "w"), indent=1)


def practise3(s):
    """ONE-TIME plugin training. Only the expert changes; the loss flows back through Qwen and the socket, changing neither."""
    T, socks, _ = setup(); p, g = socks[s]; tb, b = load_main(); f2, tr2, dv2, te2 = world(W2); f3, tr3, dv3 = world3()
    w4 = ARGS.get("w4") == "1"; f4, tr4, dv4 = world4() if w4 else ({}, [], [])
    facts = {**f2, **f3, **f4}; pool = tr2 + tr3 + tr4; everyone = list(facts)
    assert not set(pool) & (set(dv2) | set(te2) | set(dv3) | set(dv4))
    tag = ARGS.get("tag", "night"); start = ARGS.get("start", f"socket{s}-big"); name = f"socket{s}-{tag}"
    steps = 4 if SMOKE else int(ARGS.get("steps", 2000)); every = 2 if SMOKE else int(ARGS.get("every", 250)); lr = float(ARGS.get("lr", 2e-4))
    nq = int(ARGS.get("q", 48)); r = random.Random(78); torch.manual_seed(78); tok, m = S2.load(start); m = m.float().requires_grad_(True)
    only = int(ARGS.get("only", 0))  # only=k: only the output stage (last k layers and the final norm) changes; the knowledge below stays
    if only: m.requires_grad_(False); [w.requires_grad_(True) for w in last(m, only)]
    facts_of, stories_ = lessons(tok, r); P = Quiz(tok, tb, facts, pool); D3 = Quiz(tok, tb, facts, dv3[:6] if SMOKE else dv3); D2 = Quiz(tok, tb, facts, dv2[:4] if SMOKE else dv2)
    Ds = [D3, D2] + ([Quiz(tok, tb, facts, dv4)] if w4 else []); plug = Plug(b, J)
    def dev():  # with W4, its 100 never-practised characters choose (they are stored as later knowledge will be)
        m.eval(); v = [100 * Q.mark(b, plug, translate(p, Q.states(m)), g)["choice"].mean().item() for Q in Ds]; m.train()
        return v, v[2] if w4 else (v[0] * len(D3.items) + v[1] * len(D2.items)) / (len(D3.items) + len(D2.items))
    opt = torch.optim.AdamW([w for w in m.parameters() if w.requires_grad], lr=lr, weight_decay=0.01); best = (-1.0, None, 0); t = time.time(); curve = []; hit = []
    for i in range(steps + 1):
        if i % every == 0:
            v, both = dev(); curve.append([i] + v); acc = 100 * sum(hit) / max(1, len(hit)); hit = []
            if both > best[0]: best = (both, {k: w.detach().cpu().clone() for k, w in m.state_dict().items()}, i)
            print(f"{name} step {i}: never-practised characters {v[0]:.1f}% (200 new) {v[1]:.1f}% (30 old){f" {v[2]:.1f}% (100 W4)" if w4 else ""}; practice questions {acc:.1f}%; {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gg in opt.param_groups: gg["lr"] = lr * min(1, (i + 1) / 50) * (1 - i / steps)
        for sel in torch.randint(len(P.items), (nq,), device=DEV).split(12):  # in groups of 12 to fit in memory
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): h = P.expert(m, sel)
            lg = b.lm_head(P.qwen(b, plug, translate(p, h), g, sel)).float()
            (F.cross_entropy(lg, P.gold[sel]) * len(sel) / nq).backward(); hit += (lg.argmax(1) == P.gold[sel]).tolist()
        ordinary_step(m, facts_of(facts, everyone, 24), stories_(8), T, p, r)
        nn.utils.clip_grad_norm_([w for w in m.parameters() if w.requires_grad], 1.0); opt.step(); opt.zero_grad()
    plug.h.remove(); m.load_state_dict(best[1]); m.eval(); torch.save(best[1], f"{OUT}/{name}.pt")
    res = dict(args=ARGS, curve=curve, dev_best=best[0], best_step=best[2], match=SF.match(m, p, T), alone=alone_all(tok, m, facts, everyone))
    print(f"{name}: best {best[0]:.1f}% on never-practised characters at step {best[2]}; matched {res['match']:.1f}%; expert alone {res['alone']:.1f}%", flush=True)
    json.dump(res, open(f"{OUT}/night-practise-{name}.json", "w"), indent=1)


def held_words():
    """hold=1: every fourth answer word of each kind (19 of 73) is never practised as an answer, nor used to choose when to stop."""
    return {w for k in R.KINDS for w in R.WORDS[k][::4]}


def practise4(s):
    """ONE-TIME plugin training of the expert's speaker only: the rest of the expert, the socket and Qwen never change.
       The speaker sees only what the expert is about to say (never the character's name), so it cannot learn characters by heart."""
    T, socks, _ = setup(); p, g = socks[s]; tb, b = load_main(); f2, tr2, dv2, te2 = world(W2); facts = dict(f2); pool = list(tr2)
    dvs = [("30 old", dv2[:4] if SMOKE else dv2)]
    if ARGS.get("w3") == "1": f3, tr3, dv3 = world3(); facts.update(f3); pool += tr3; dvs.append(("200 W3", dv3[:6] if SMOKE else dv3))
    if ARGS.get("w4") == "1": f4, tr4, dv4 = world4(); facts.update(f4); pool += tr4; dvs.append(("100 W4", dv4))
    assert not set(pool) & set().union(*[set(d) for _, d in dvs]) and not set(pool) & set(te2)
    start = ARGS.get("start", f"socket{s}-fitfirst"); name = f"socket{s}-{ARGS.get('tag', 'speak')}"; tok, m = S2.load(start)
    steps = 4 if SMOKE else int(ARGS.get("steps", 1000)); every = 2 if SMOKE else int(ARGS.get("every", 100)); lr = float(ARGS.get("lr", 1e-2)); nq = int(ARGS.get("q", 48))
    torch.manual_seed(int(ARGS.get("seed", 79))); C = torch.zeros(m.lm_head.weight.shape[0], m.config.hidden_size, device=DEV, requires_grad=True)
    if ARGS.get("init"): C.data.copy_(torch.load(f"{OUT}/socket{s}-{ARGS['init']}-speaker.pt")["C"].to(DEV))  # start from another speaker (e.g. the story speaker)
    hold = held_words() if ARGS.get("hold") == "1" else set(); ok_item = lambda Q: torch.tensor([facts[n][k] not in hold for n, k in Q.items])
    opt = torch.optim.Adam([C], lr=lr); P = Quiz(tok, tb, facts, pool); He = P.states(m); Ds = [(k, Quiz(tok, tb, facts, d)) for k, d in dvs]
    allowed = torch.nonzero(ok_item(P)).flatten().to(DEV); Dm = [ok_item(Q) for _, Q in Ds]
    if hold: print(f"{len(hold)} answer words held out: {len(allowed)} of {len(P.items)} practice questions remain", flush=True)
    De = [Q.states(m) for _, Q in Ds]; plug = Plug(b, J); best = (-1.0, None, 0); t = time.time(); curve = []; hit = []
    for i in range(steps + 1):
        if i % every == 0:
            with torch.no_grad(): v = [100 * Q.mark(b, plug, translate(p, speak(m, e, C)), g)["choice"][dm].mean().item() for (_, Q), e, dm in zip(Ds, De, Dm)]
            curve.append([i] + v); acc = 100 * sum(hit) / max(1, len(hit)); hit = []; score = v[-1]
            if score > best[0]: best = (score, C.detach().cpu().clone(), i)
            print(f"{name} step {i}: never-practised characters " + " ".join(f"{x:.1f}% ({k})" for (k, _), x in zip(Ds, v)) + f"; practice questions {acc:.1f}%; {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gg in opt.param_groups: gg["lr"] = lr * min(1, (i + 1) / 20) * (1 - i / steps)
        for sel in allowed[torch.randint(len(allowed), (nq,), device=DEV)].split(12):
            lg = b.lm_head(P.qwen(b, plug, translate(p, speak(m, He[sel], C)), g, sel)).float()
            (F.cross_entropy(lg, P.gold[sel]) * len(sel) / nq).backward(); hit += (lg.argmax(1) == P.gold[sel]).tolist()
        opt.step(); opt.zero_grad()
    plug.h.remove(); torch.save(dict(C=best[1], start=start), f"{OUT}/{name}-speaker.pt")
    res = dict(args=ARGS, curve=curve, dev_best=best[0], best_step=best[2], pool=len(pool))
    print(f"{name}: best {best[0]:.1f}% on never-practised characters ({dvs[-1][0]}) at step {best[2]}", flush=True)
    json.dump(res, open(f"{OUT}/night-practise-{name}.json", "w"), indent=1)


@torch.no_grad()
def story_pool(tok, m, tb, n_texts, skip):
    """Places in ordinary stories where the expert itself predicts the next word right, and that word is one piece for both
       models: (Qwen's tokens up to there, the expert's numbers there, Qwen's token for the word). Stories from far past the
       Rosetta text (which starts at story 300,000); any story naming an invented character is left out."""
    names = set(world(R.W1)[0]) | set(world(W2)[0]) | set(world3()[0]) | set(world4()[0]); out, used = [], 0
    for i, st in enumerate(R.stories("train")):
        if i < skip: continue
        if used == n_texts: break
        st = st[:600]
        if names & set(re.findall(r"[A-Za-z]+", st)): continue
        used += 1; ia, ea = R.ends(tok, st, 1); ib, eb = R.ends(tb, st, 0); cand = []
        for k in re.finditer(r"(?<=[A-Za-z]) ([A-Za-z]+)", st):
            q, w = k.start(), k.group(1); te = tok.encode(" " + w, add_special_tokens=False); tq = tb.encode(" " + w, add_special_tokens=False)
            if q in ea and q in eb and len(te) == 1 and len(tq) == 1: cand.append((q, te[0], tq[0]))
        if not cand: continue
        h = m.model(input_ids=torch.tensor([[0] + ia], device=DEV), output_hidden_states=True, use_cache=False).hidden_states[I][0]
        top = m.lm_head(h).argmax(-1)
        out += [(ib[:eb[q] + 1], h[ea[q]].float().cpu(), tq) for q, te, tq in cand if top[ea[q]].item() == te]
    return out


def practise5(s):
    """ONE-TIME plugin training of the speaker on ORDINARY STORIES ONLY: no fact question is ever used, not even to choose when
       to stop. At places where the expert knows the next word, Qwen (reading the same story through the socket) must say it."""
    T, socks, _ = setup(); p, g = socks[s]; tb, b = load_main(); start = ARGS.get("start", f"socket{s}-fitfirst"); tok, m = S2.load(start)
    name = f"socket{s}-{ARGS.get('tag', 'story')}"; nt = 40 if SMOKE else int(ARGS.get("texts", 3000))
    def cap(xs, k, seed):  # at most k places per word, so common words like "the" do not crowd out the rest
        random.Random(seed).shuffle(xs); c, out = {}, []
        for x in xs:
            if c.get(x[2], 0) < k: c[x[2]] = c.get(x[2], 0) + 1; out.append(x)
        return out
    pool = cap(story_pool(tok, m, tb, nt, 310000), int(ARGS.get("cap", 40)), 1); hold = cap(story_pool(tok, m, tb, 10 if SMOKE else 300, 400000), 5, 2)[:24 if SMOKE else 2000]
    print(f"{name}: {len(pool)} story places to practise on, {len(hold)} held out; {len({x[2] for x in pool})} different words", flush=True)
    steps = 4 if SMOKE else int(ARGS.get("steps", 1000)); every = 2 if SMOKE else int(ARGS.get("every", 100)); lr = float(ARGS.get("lr", 1e-2)); nq = int(ARGS.get("q", 48))
    torch.manual_seed(int(ARGS.get("seed", 79))); C = torch.zeros(m.lm_head.weight.shape[0], m.config.hidden_size, device=DEV, requires_grad=True)
    if ARGS.get("init"): C.data.copy_(torch.load(f"{OUT}/socket{s}-{ARGS['init']}-speaker.pt")["C"].to(DEV))  # continue from an earlier speaker
    opt = torch.optim.Adam([C], lr=lr); plug = Plug(b, J); f2, tr2, dv2, _ = world(W2); D = Quiz(tok, tb, f2, dv2[:4] if SMOKE else dv2); De = D.states(m)
    def run(batch):
        x, at = R.pad([r[0] for r in batch]); h = torch.stack([r[1] for r in batch]).to(DEV); rows = torch.arange(len(batch), device=DEV)
        plug.v = (rows, at, translate(p, speak(m, h, C)), g); out = b.model(input_ids=x, use_cache=False).last_hidden_state[rows, at]; plug.v = None
        return b.lm_head(out).float(), torch.tensor([r[2] for r in batch], device=DEV)
    best = (-1.0, None, 0); t = time.time(); curve = []; r = random.Random(80)
    for i in range(steps + 1):
        if i % every == 0:
            with torch.no_grad():
                ok = sum((lambda lg, y: (lg.argmax(1) == y).sum().item())(*run(hold[k:k + 24])) for k in range(0, len(hold), 24))
                fact = 100 * D.mark(b, plug, translate(p, speak(m, De, C)), g)["choice"].mean().item()
            v = 100 * ok / len(hold); curve.append([i, v, fact])
            if v > best[0]: best = (v, C.detach().cpu().clone(), i)
            print(f"{name} step {i}: Qwen says the expert's word at {v:.1f}% of held-out story places; (only watched, never used:) "
                  f"fact questions about the 30 old settings characters {fact:.1f}%; {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gg in opt.param_groups: gg["lr"] = lr * min(1, (i + 1) / 20) * (1 - i / steps)
        for k in range(0, nq, 12):
            lg, y = run(r.sample(pool, 12)); (F.cross_entropy(lg, y) * 12 / nq).backward()
        opt.step(); opt.zero_grad()
    plug.h.remove(); torch.save(dict(C=best[1], start=start), f"{OUT}/{name}-speaker.pt")
    json.dump(dict(args=ARGS, curve=curve, best=best[0], best_step=best[2], places=len(pool), words=len({x[2] for x in pool})), open(f"{OUT}/night-practise-{name}.json", "w"), indent=1)
    print(f"{name}: best {best[0]:.1f}% on held-out story places at step {best[2]}", flush=True)


def cap_words(xs, k, seed):
    """At most k places per word, so common words like "the" do not crowd out the rest."""
    random.Random(seed).shuffle(xs); c, out = {}, []
    for x in xs:
        if c.get(x[2], 0) < k: c[x[2]] = c.get(x[2], 0) + 1; out.append(x)
    return out


@torch.no_grad()
def gap_places(b, places, kmin, kmax, seed):
    """KNOWLEDGE GAP: Qwen reads only the last K pieces before each place (K from kmin to kmax), so it usually cannot know the
       word, just as it cannot know an invented fact; places where plain Qwen still says the word are dropped.
       The expert's numbers stay those of the WHOLE story, so the expert knows what Qwen does not."""
    r = random.Random(seed); out = []
    for k in range(0, len(places), 64):
        batch = places[k:k + 64]; cut = [x[0][-r.randint(kmin, kmax):] for x in batch]; x, at = R.pad(cut)
        top = b.lm_head(b.model(input_ids=x, use_cache=False).last_hidden_state[torch.arange(len(cut), device=DEV), at]).argmax(-1).tolist()
        out += [(c, x0[1], x0[2]) for c, x0, t in zip(cut, batch, top) if t != x0[2]]
    return out


def story_places(tok, m, tb, b, nt, capk, kmin, kmax):
    """The practise6 places (whole-story, knowledge-gap, and their held-out sets), built once and kept on disk."""
    path = f"{OUT}/storyplaces-{nt}-{capk}-{kmin}-{kmax}.pt"
    if os.path.exists(path) and not SMOKE: return torch.load(path)
    full = cap_words(story_pool(tok, m, tb, nt, 310000), capk, 1)
    hold_full = cap_words(story_pool(tok, m, tb, 10 if SMOKE else 300, 400000), 5, 2)[:24 if SMOKE else 2000]
    out = dict(full=full, hold_full=hold_full, gap=gap_places(b, full, kmin, kmax, 3), hold_gap=gap_places(b, hold_full, kmin, kmax, 4))
    torch.save(out, path); return out


def practise7(s):
    """ONE-TIME training of a WORD-VECTOR speaker on ordinary stories only (knowledge-gap and whole-story places, as practise6):
       the shared part M (384 x 384) turns the expert's own output vector of a word into its code, so it must work for thousands of
       words at once and carries over to words never practised. The per-word table C is taken from an earlier speaker (init=TAG)
       and kept as it is (trainC=1: trained too). No fact question is used, not even to choose when to stop."""
    T, socks, _ = setup(); p, g = socks[s]; tb, b = load_main(); start = ARGS.get("start", f"socket{s}-fitfirst"); tok, m = S2.load(start)
    name = f"socket{s}-{ARGS.get('tag', 'wordvec')}"; nt = 40 if SMOKE else int(ARGS.get("texts", 6000))
    P = story_places(tok, m, tb, b, nt, int(ARGS.get("cap", 40)), int(ARGS.get("kmin", 3)), int(ARGS.get("kmax", 10)))
    full, gap, hold_full, hold_gap = P["full"], P["gap"], P["hold_full"], P["hold_gap"]
    print(f"{name}: {len(full)} story places ({len({x[2] for x in full})} words), {len(gap)} with a knowledge gap; held out {len(hold_full)} and {len(hold_gap)}", flush=True)
    steps = 4 if SMOKE else int(ARGS.get("steps", 1500)); every = 2 if SMOKE else int(ARGS.get("every", 100)); lr = float(ARGS.get("lr", 2e-3))
    nq = int(ARGS.get("q", 48)); ng = round(nq * float(ARGS.get("mix", 0.67)) / 12) * 12; torch.manual_seed(int(ARGS.get("seed", 79)))
    C = torch.zeros(m.lm_head.weight.shape[0], m.config.hidden_size, device=DEV)
    if ARGS.get("init"): C.copy_(torch.load(f"{OUT}/socket{s}-{ARGS['init']}-speaker.pt", map_location=DEV)["C"].to(DEV))
    M = torch.zeros(m.config.hidden_size, m.config.hidden_size, device=DEV, requires_grad=True); E = m.lm_head.weight.float().detach()
    params = [M] + ([C.requires_grad_(True)] if ARGS.get("trainC") == "1" else [])
    opt = torch.optim.Adam([dict(params=[M], lr=lr)] + ([dict(params=[C], lr=float(ARGS.get("lrC", 1e-2)))] if len(params) > 1 else []))
    plug = Plug(b, J); f2, tr2, dv2, _ = world(W2); D = Quiz(tok, tb, f2, dv2[:4] if SMOKE else dv2); He = torch.cat([D.expert(m, sel).float() for sel in torch.arange(len(D.items), device=DEV).split(100)])
    table = lambda: C + E @ M
    def run(batch):
        x, at = R.pad([r[0] for r in batch]); h = torch.stack([r[1] for r in batch]).to(DEV); rows = torch.arange(len(batch), device=DEV)
        plug.v = (rows, at, translate(p, speak(m, h, table())), g); out = b.model(input_ids=x, use_cache=False).last_hidden_state[rows, at]; plug.v = None
        return b.lm_head(out).float(), torch.tensor([r[2] for r in batch], device=DEV)
    def score(places):
        with torch.no_grad(): return 100 * sum((lambda lg, y: (lg.argmax(1) == y).sum().item())(*run(places[k:k + 24])) for k in range(0, len(places), 24)) / len(places)
    best = (-1.0, None, 0); t = time.time(); curve = []; r = random.Random(81)
    for i in range(steps + 1):
        if i % every == 0:
            vg, vf = score(hold_gap), score(hold_full)
            with torch.no_grad(): fact = 100 * D.mark(b, plug, translate(p, speak(m, He, table())), g)["choice"].mean().item()
            curve.append([i, vg, vf, fact])
            if vg > best[0]:
                best = (vg, dict(C=C.detach().cpu().clone(), M=M.detach().cpu().clone()), i)
                torch.save(dict(**best[1], start=start, step=i, partial=True), f"{OUT}/{name}-speaker.pt")  # best so far, kept on disk
            print(f"{name} step {i}: Qwen says the expert's word at {vg:.1f}% of held-out GAP places, {vf:.1f}% of held-out whole-story places; "
                  f"(only watched, never used:) fact questions about the 30 old settings characters {fact:.1f}%; {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gr in opt.param_groups: gr["lr"] = gr.setdefault("base", gr["lr"]) * min(1, (i + 1) / 20) * (1 - i / steps)
        for k in range(0, nq, 12):
            lg, y = run(r.sample(gap, 12) if k < ng else r.sample(full, 12)); (F.cross_entropy(lg, y) * 12 / nq).backward()
        opt.step(); opt.zero_grad()
    plug.h.remove(); torch.save(dict(**best[1], start=start), f"{OUT}/{name}-speaker.pt")
    json.dump(dict(args=ARGS, curve=curve, best=best[0], best_step=best[2], places=len(full), gap=len(gap), words=len({x[2] for x in full})),
              open(f"{OUT}/night-practise-{name}.json", "w"), indent=1)
    print(f"{name}: best {best[0]:.1f}% on held-out gap places at step {best[2]}", flush=True)


def practise6(s):
    """ONE-TIME plugin training of the speaker on ORDINARY STORIES ONLY, with a knowledge gap: at most places Qwen sees only the
       last few words, while the expert has read the whole story, so the plug itself must carry the word (as it must carry an
       invented fact). The rest are ordinary story places with the whole story (as practise5), so Qwen still reads normal text well.
       No fact question is ever used, not even to choose when to stop (held-out gap places choose)."""
    T, socks, _ = setup(); p, g = socks[s]; tb, b = load_main(); start = ARGS.get("start", f"socket{s}-fitfirst"); tok, m = S2.load(start)
    name = f"socket{s}-{ARGS.get('tag', 'gap')}"; nt = 40 if SMOKE else int(ARGS.get("texts", 2000)); kmin, kmax = int(ARGS.get("kmin", 3)), int(ARGS.get("kmax", 10))
    full = cap_words(story_pool(tok, m, tb, nt, 310000), int(ARGS.get("cap", 40)), 1)
    hold_full = cap_words(story_pool(tok, m, tb, 10 if SMOKE else 300, 400000), 5, 2)[:24 if SMOKE else 2000]
    gap, hold_gap = gap_places(b, full, kmin, kmax, 3), gap_places(b, hold_full, kmin, kmax, 4)
    print(f"{name}: {len(full)} story places ({len({x[2] for x in full})} words), {len(gap)} of them with a knowledge gap; "
          f"held out {len(hold_full)} and {len(hold_gap)}", flush=True)
    steps = 4 if SMOKE else int(ARGS.get("steps", 1000)); every = 2 if SMOKE else int(ARGS.get("every", 100)); lr = float(ARGS.get("lr", 1e-2))
    nq = int(ARGS.get("q", 48)); ng = round(nq * float(ARGS.get("mix", 0.67)) / 12) * 12
    torch.manual_seed(int(ARGS.get("seed", 79))); C = torch.zeros(m.lm_head.weight.shape[0], m.config.hidden_size, device=DEV, requires_grad=True)
    if ARGS.get("init"): C.data.copy_(torch.load(f"{OUT}/socket{s}-{ARGS['init']}-speaker.pt")["C"].to(DEV))  # continue from an earlier speaker
    opt = torch.optim.Adam([C], lr=lr); plug = Plug(b, J); f2, tr2, dv2, _ = world(W2); D = Quiz(tok, tb, f2, dv2[:4] if SMOKE else dv2); De = D.states(m)
    def run(batch):
        x, at = R.pad([r[0] for r in batch]); h = torch.stack([r[1] for r in batch]).to(DEV); rows = torch.arange(len(batch), device=DEV)
        plug.v = (rows, at, translate(p, speak(m, h, C)), g); out = b.model(input_ids=x, use_cache=False).last_hidden_state[rows, at]; plug.v = None
        return b.lm_head(out).float(), torch.tensor([r[2] for r in batch], device=DEV)
    def score(places):
        with torch.no_grad(): return 100 * sum((lambda lg, y: (lg.argmax(1) == y).sum().item())(*run(places[k:k + 24])) for k in range(0, len(places), 24)) / len(places)
    best = (-1.0, None, 0); t = time.time(); curve = []; r = random.Random(80)
    for i in range(steps + 1):
        if i % every == 0:
            vg, vf = score(hold_gap), score(hold_full)
            with torch.no_grad(): fact = 100 * D.mark(b, plug, translate(p, speak(m, De, C)), g)["choice"].mean().item()
            curve.append([i, vg, vf, fact])
            if vg > best[0]:
                best = (vg, C.detach().cpu().clone(), i)
                torch.save(dict(C=best[1], start=start, step=i, partial=True), f"{OUT}/{name}-speaker.pt")  # best so far, kept on disk
            print(f"{name} step {i}: Qwen says the expert's word at {vg:.1f}% of held-out GAP places, {vf:.1f}% of held-out whole-story places; "
                  f"(only watched, never used:) fact questions about the 30 old settings characters {fact:.1f}%; {time.time() - t:.0f}s", flush=True)
        if i == steps: break
        for gg in opt.param_groups: gg["lr"] = lr * min(1, (i + 1) / 20) * (1 - i / steps)
        for k in range(0, nq, 12):
            lg, y = run(r.sample(gap, 12) if k < ng else r.sample(full, 12)); (F.cross_entropy(lg, y) * 12 / nq).backward()
        opt.step(); opt.zero_grad()
    plug.h.remove(); torch.save(dict(C=best[1], start=start), f"{OUT}/{name}-speaker.pt")
    json.dump(dict(args=ARGS, curve=curve, best=best[0], best_step=best[2], places=len(full), gap=len(gap), words=len({x[2] for x in full})),
              open(f"{OUT}/night-practise-{name}.json", "w"), indent=1)
    print(f"{name}: best {best[0]:.1f}% on held-out gap places at step {best[2]}", flush=True)


def newtest(s):
    """The plugin test on a brand-new world: learn its facts the ordinary way, then plug in and ask, with no further training."""
    seed = int(ARGS["seed"]); n = 8 if SMOKE else int(ARGS.get("n", 100)); kind = "final" if seed >= 100 else "tuning"
    start = ARGS.get("start", f"socket{s}-night"); tag = ARGS.get("tag", ARGS.get("speaker", start))
    out = f"{OUT}/night-{kind}-{tag}-seed{seed}.json"
    if kind == "final" and os.path.exists(out) and not SMOKE: sys.exit(f"{out} exists: a final world is scored only once")
    kinds = use_new_words(ARGS["newwords"]) if ARGS.get("newwords") else None; ak = lambda tok, m, f, nm: alone_k(tok, m, f, nm, kinds) if kinds else alone(tok, m, f, nm)
    T, socks, old = setup(); p, g = socks[s]; fn, names = fresh_world(seed, n, kinds); f2 = world(W2)[0]; f3, tr3, dv3 = world3(); known = {**f2, **f3, **(world4()[0] if ARGS.get("w4") == "1" else {})}
    sp = ARGS.get("speaker"); spd = torch.load(f"{OUT}/socket{s}-{sp}-speaker.pt", map_location=DEV) if sp else None
    if sp: start = ARGS.get("start", spd["start"])
    g = float(ARGS.get("blend", g)); tau = float(ARGS.get("sure", 0))  # blend=: how far Qwen's numbers move; sure=: see gated()
    tok, m = S2.load(start); _, m0 = S2.load(start); before = ak(tok, m, fn, names)
    steps = 6 if SMOKE else int(ARGS.get("steps", 1500)); lr = float(ARGS.get("lr", 3e-4))
    m = learn(m, tok, [(fn, names, int(ARGS.get("rows", 20))), (known, list(known), 8)], T, p, steps, lr, seed, f"new world {seed}", int(ARGS.get("keep", 0)))
    res = dict(args=ARGS, kind=kind, names=names, kinds=kinds or R.KINDS, alone_before=before, alone=ak(tok, m, fn, names), alone_known=alone(tok, m, known, list(known)[:400]))
    C = speaker_table(m, spd) if sp else None; C0 = speaker_table(m0, spd) if sp else None  # each expert speaks with its own word vectors
    tb, b = load_main(); Q = Quiz(tok, tb, fn, names, kinds); e = Q.states(m, C); marks = {}
    marks["plain Qwen"] = Q.mark(b); pl = Plug(b, J)
    assert torch.equal(Q.mark(b, pl, translate(p, e), 0.0)["said"], marks["plain Qwen"]["said"]), "blend 0 changed Qwen"
    tries = {"real": translate(p, e), "before it learned these facts": translate(p, Q.states(m0, C0)), "expert hears another name": translate(p, e[Q.wrongrow])}
    if s == "A": tries.update({f"scrambled {q + 1}": translate(old, e, q) for q in range(3)})
    su = Q.sure(m); sure_of = {"before it learned these facts": Q.sure(m0), "expert hears another name": su[Q.wrongrow]}  # each version's own sureness
    res.update(blend=g, sure=tau, plug_on={k: 100 * (sure_of.get(k, su) >= tau).float().mean().item() for k in tries})
    for k, z in tries.items(): marks[k] = Q.mark(b, pl, z, gated(g, sure_of.get(k, su), tau))
    cmp = ARGS.get("compare"); g0 = socks[s][1]  # compare=TAG: the plug as it was before (speaker TAG, push 1, the socket's blend, everywhere)
    if cmp: Cc = speaker_table(m, torch.load(f"{OUT}/socket{s}-{cmp}-speaker.pt", map_location=DEV)); marks[f"before refinement ({cmp})"] = Q.mark(b, pl, translate(p, Q.states(m, Cc, push=1.0)), g0)
    pl.h.remove(); del m0
    res["scores"] = {k: [100 * v["choice"].mean().item(), 100 * v["free"].mean().item()] for k, v in marks.items()}
    print(f"\n=== plugin test, {kind} world {seed}: {len(Q.items)} questions about {n} brand-new characters (expert alone {res['alone_before']:.1f}% before learning them, "
          f"{res['alone']:.1f}% after; old facts kept {res['alone_known']:.1f}%)\nblend {g:.2f}, push {ARGS.get('push', 1)}, sure {tau}: the plug works at "
          f"{res['plug_on']['real']:.1f}% of the questions\n{'version':40s} right choice   said it freely")
    for k, v in res["scores"].items(): print(f"{k:40s} {v[0]:6.1f}%       {v[1]:6.1f}%")
    if ARGS.get("hold") == "1":  # the answer words the speaker never practised, scored apart from the rest
        hw = held_words(); hm = torch.tensor([fn[nm][k] in hw for nm, k in Q.items]); res["held_words"] = sorted(hw)
        res["split"] = {k: [100 * v["choice"][hm].mean().item(), 100 * v["choice"][~hm].mean().item(), int(hm.sum()), int((~hm).sum())] for k, v in marks.items()}
        for k, v in res["split"].items(): print(f"{k:40s} answer word never practised {v[0]:6.1f}% ({v[2]} questions); practised {v[1]:6.1f}% ({v[3]})")
    res["beats"] = {k: beats(marks["real"]["choice"], marks[k]["choice"], n) for k in marks if k != "real"}
    for k, d in res["beats"].items(): print(f"real minus {k}: {d[0]:+.1f} points (95% range {d[1]:+.1f} to {d[2]:+.1f})")
    res["passes"] = all(d[1] > 0 for k, d in res["beats"].items() if not k.startswith("before refinement")); res["target"] = res["scores"]["real"][0] >= 93  # the comparison is not a check
    if kind == "final" or ARGS.get("harm") == "1":  # Qwen's error on ordinary unseen text, plain and with this plug (same settings)
        hs = {"plugged": (lambda z: translate(p, speak(m, z, C)), g, tau)}
        if cmp: hs["before refinement"] = (lambda z: translate(p, speak(m, z, Cc, 1.0)), g0, 0)
        hg = harm_grid(tok, m, tb, b, R.rosetta_text()[1][:5 if SMOKE else 100], hs); res["harm"] = [hg["plain"], hg["plugged"]]
        if cmp: res["harm_before_refinement"] = hg["before refinement"]
    print(f"socket {s}: {'PASS' if res['passes'] else 'no pass'} against every check; target 93%: {'REACHED' if res['target'] else 'not reached'}"
          + (f"; Qwen's error on ordinary text {res['harm'][0]:.2f} plain, {res['harm'][1]:.2f} plugged" if "harm" in res else "")
          + (f" ({res['harm_before_refinement']:.2f} with the plug before refinement)" if "harm_before_refinement" in res else ""), flush=True)
    res["examples"] = [[question(*Q.items[q]), fn[Q.items[q][0]][Q.items[q][1]], tb.decode([marks["plain Qwen"]["said"][q]]), tb.decode([marks["real"]["said"][q]])]
                       for q in sorted(random.Random(0).sample(range(len(Q.items)), min(24, len(Q.items))))]
    json.dump(res, open(out, "w"), indent=1)


def diag(s):
    """Where does the answer fade? A TUNING world (seed < 100) is learned once, as in newtest, and the learned expert is kept
       (out/rosetta/diag-S-seedN.pt) so that every station can be measured on the same questions:
       the expert's own guess, the speaker (its own mix, its top word only, a sharper mix, and the right word given for sure),
       the socket's numbers read straight by Qwen's output head, and Qwen's answer at several blends; by kind and by word."""
    seed = int(ARGS["seed"]); assert seed < 100, "diagnosis only on tuning worlds"; n = 8 if SMOKE else int(ARGS.get("n", 100))
    kinds = use_new_words(ARGS["newwords"]) if ARGS.get("newwords") else None; ks = kinds or R.KINDS
    T, socks, _ = setup(); p, g = socks[s]; fn, names = fresh_world(seed, n, kinds); known = {**world(W2)[0], **world3()[0]}
    start = ARGS.get("start", f"socket{s}-fitfirst"); path = f"{OUT}/diag-{s}-seed{seed}.pt"; tok, m = S2.load(start)
    if os.path.exists(path): m.load_state_dict(torch.load(path, map_location=DEV)); m.float()
    else:
        m = learn(m, tok, [(fn, names, 20), (known, list(known), 8)], T, p, 6 if SMOKE else 1500, 3e-4, seed, f"diag world {seed}")
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, path)
    res = dict(args=ARGS, kinds=ks, alone=alone_k(tok, m, fn, names, ks)); tb, b = load_main(); Q = Quiz(tok, tb, fn, names, kinds); N = len(Q.items)
    ge = torch.tensor([tok.encode(" " + fn[nm][k], add_special_tokens=False)[0] for nm, k in Q.items], device=DEV)
    with torch.no_grad():
        h = torch.cat([Q.expert(m, sel).float() for sel in torch.arange(N, device=DEV).split(100)]); le = m.lm_head(h.to(m.lm_head.weight.dtype)).float()
    top = le.argmax(1); pe = le.softmax(-1)
    res["expert"] = dict(top1=100 * (top == ge).float().mean().item(), p_right=100 * pe.gather(1, ge[:, None]).mean().item(), alone=res["alone"])
    print(f"\n=== diagnosis, world {seed} ({', '.join(ks)}): {N} questions\nexpert alone (choice among answer words) {res['alone']:.1f}%; "
          f"its own top word is the answer {res['expert']['top1']:.1f}%; its average sureness of the answer {res['expert']['p_right']:.1f}%")
    pl = Plug(b, J); kind_of = [k for _, k in Q.items]; word_of = [fn[nm][k] for nm, k in Q.items]
    def ask(z, gg): return Q.mark(b, pl, z, gg)["choice"]
    @torch.no_grad()
    def lens(y):  # what Qwen's own output head reads straight from the socket's numbers (before Qwen's last floor mixes them in)
        out = []
        for sel in torch.arange(N, device=DEV).split(50):
            lg = b.lm_head(b.model.norm(y[sel].to(b.lm_head.weight.dtype))).float()
            out.append(torch.stack([Q.f[kind_of[i]][lg[j, Q.f[kind_of[i]]].argmax()] for j, i in enumerate(sel.tolist())]) == Q.gold[sel])
        return torch.cat(out).float().cpu()
    plain = Q.mark(b)["choice"]; res["plain Qwen"] = 100 * plain.mean().item(); print(f"plain Qwen {res['plain Qwen']:.1f}%")
    res["speakers"] = {}
    for sp in ARGS.get("speakers", "story2,story2hold,speak120").split(","):
        C = None if sp == "none" else speaker_table(m, torch.load(f"{OUT}/socket{s}-{sp}-speaker.pt", map_location=DEV)); r = {}
        z = {"its own mix (as tested)": speak(m, h, C)}
        if C is not None:
            z.update({"its top word only": h + C[top], "sharper mix (x2)": h + torch.softmax(2 * le, -1) @ C, "the right word, for sure": h + C[ge],
                      })
        for k, v in z.items():
            y = translate(p, v); c = ask(y, g); r[k] = 100 * c.mean().item()
            if k.startswith("its own mix"):
                r["socket's numbers read straight"] = 100 * lens(y).mean().item()
                r["blends"] = {str(gg): 100 * ask(y, gg).mean().item() for gg in (0.5, 1.0, 1.25, 1.5)}
                if C is not None:  # how loud the speaker is (push) against how far Qwen's numbers move (blend)
                    code = speak(m, h, C) - h
                    r["push x blend"] = {f"push {a} blend {gg}": 100 * ask(translate(p, h + a * code), gg).mean().item() for a in (1, 1.5, 2, 3, 4) for gg in (g, 1.0)}
                r["by kind"] = {kk: 100 * c[[i for i in range(N) if kind_of[i] == kk]].mean().item() for kk in ks}
                ws = sorted(set(word_of)); r["by word"] = {w: [100 * c[[i for i in range(N) if word_of[i] == w]].mean().item(), word_of.count(w)] for w in ws}
                r["expert top1 right, plug wrong"] = int(((top == ge).cpu() & (c == 0)).sum()); r["expert top1 wrong"] = int((top != ge).sum())
        if ARGS.get("grid", "1") == "1":  # push x blend x sure: right answers here, and Qwen's error on ordinary unseen text
            code = None if C is None else speak(m, h, C) - h; suq = pe.max(-1).values
            grid = [(a, gg, tau) for a in ((1, 2, 3) if C is not None else (1,)) for gg in (g, 1.0, 1.25) for tau in (0, 0.5, 0.9)]
            nm = lambda a, gg, tau: f"push {a} blend {gg:.2f} sure {tau}"
            f_of = lambda a: (lambda z: translate(p, z if C is None else z + a * (speak(m, z, C) - z)))
            hg = harm_grid(tok, m, tb, b, R.rosetta_text()[1][:int(ARGS.get("htexts", 5 if SMOKE else 100))], {nm(*k): (f_of(k[0]), k[1], k[2]) for k in grid})
            r["grid"] = {"plain Qwen": [res["plain Qwen"], hg["plain"]]}
            r["grid"].update({nm(*k): [100 * ask(translate(p, h if code is None else h + k[0] * code), gated(k[1], suq, k[2])).mean().item(), hg[nm(*k)]] for k in grid})
        res["speakers"][sp] = r
        print(f"\n--- speaker {sp} (blend {g:.2f})")
        for k, v in r.items():
            if isinstance(v, float): print(f"  {k:40s} {v:6.1f}%")
        print("  blends: " + ", ".join(f"{k} {v:.1f}%" for k, v in r["blends"].items()))
        if "push x blend" in r: print("  push x blend: " + ", ".join(f"{k} {v:.1f}%" for k, v in r["push x blend"].items()))
        print("  by kind: " + ", ".join(f"{k} {v:.1f}%" for k, v in r["by kind"].items()))
        if "grid" in r:
            print("  push x blend x sure: right choice, Qwen's error on ordinary text")
            for k, v in r["grid"].items(): print(f"    {k:34s} {v[0]:6.1f}%  {v[1]:.3f}")
        print("  by word: " + " ".join(f"{w}:{v[0]:.0f}%" for w, v in sorted(r["by word"].items(), key=lambda x: x[1][0])))
        print(f"  expert's top word right but plug wrong: {r['expert top1 right, plug wrong']}; expert's top word wrong: {r['expert top1 wrong']}", flush=True)
    pl.h.remove(); json.dump(res, open(f"{OUT}/night-diag-{s}-seed{seed}" + (f"-{ARGS['tag']}" if ARGS.get("tag") else "") + ".json", "w"), indent=1)


ARGS = {}
if __name__ == "__main__":
    cmd, s = sys.argv[1], sys.argv[2]; ARGS.update(a.split("=", 1) for a in sys.argv[3:])
    print(f"##### {cmd} {s} {ARGS} {time.ctime()}", flush=True); dict(teach3=teach3, teach4=teach4, practise3=practise3, practise4=practise4, practise5=practise5, newtest=newtest, diag=diag, practise6=practise6, practise7=practise7)[cmd](s)
