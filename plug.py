"""Can a skill learned on one model be plugged into a different one through translators?
   home  = our story model (384 numbers per word).   guest = Qwen3.5-0.8B (1024 numbers per word, other tokenizer).
   plug.py skill      train the execution layer on the home model ("cheerful stories")
   plug.py fit        read the same stories with both models and fit the two translators
   plug.py test       plug it in and compare with controls"""
import json, os, re, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from prepare import stories
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/plug"; os.makedirs(OUT, exist_ok=True)
QWEN = os.environ.get("QWEN_DIR") or f"{HERE}/models/Qwen3.5-0.8B"  # Qwen/Qwen3.5-0.8B from Hugging Face
HOME_LAYER, GUEST_LAYERS = 4, [6, 9, 12, 15, 18]
torch.set_num_threads(4); torch.manual_seed(0)

# TAUGHT words pick the training stories. UNTAUGHT words never do: they show whether the mood carries over, not a word list.
TAUGHT = "happy happily smile smiled smiling love loved fun laugh laughed laughing excited glad joy".split()
UNTAUGHT = "hug hugged cheer cheered proud wonderful thank thanked beautiful giggled best friends kind enjoyed great".split()
SAD = "sad cry cried crying scared afraid angry hurt lost alone upset worried mad broke broken dark bad fell mean sorry".split()
words = lambda s: re.findall(r"[a-z]+", s.lower())
rate = lambda texts, L: 100 * sum(w in L for t in texts for w in words(t)) / max(1, sum(len(words(t)) for t in texts))


class Skill(nn.Module):
    """The execution layer: reads the home model's 384 numbers and returns a push to add to them."""
    def __init__(self, d=384, r=64):
        super().__init__(); self.norm = nn.LayerNorm(d); self.a = nn.Linear(d, r); self.b = nn.Linear(r, d)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)
    def forward(self, h): return self.b(F.gelu(self.a(self.norm(h))))


def home():
    return (AutoTokenizer.from_pretrained(f"{HERE}/out/tokenizer"),
            AutoModelForCausalLM.from_pretrained(f"{HERE}/out/tiny").eval().requires_grad_(False))
def guest():
    return (AutoTokenizer.from_pretrained(QWEN),
            AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).eval().requires_grad_(False))
def hook(model, layer, push):
    """Add push(h) to the output of layer number `layer` (1 = first)."""
    def f(_, __, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h + push(h)
        return (h,) + out[1:] if isinstance(out, tuple) else h
    return model.model.layers[layer - 1].register_forward_hook(f)


def skill():
    tok, m = home(); pool = []
    for i, s in enumerate(stories("train")):
        if i == 120000: break
        w = words(s)[40:]
        if len(w) > 60: pool.append((sum(x in TAUGHT for x in w) / len(w) - sum(x in SAD for x in w) / len(w), s))
    pool.sort(key=lambda p: -p[0]); good = [s for _, s in pool[:6000]]
    print(f"{len(good)} most cheerful of {len(pool)} stories", flush=True)
    ids = [torch.tensor([0] + tok.encode(s, add_special_tokens=False)[:191]) for s in good]
    ids = [x for x in ids if len(x) >= 96]
    e = Skill(); opt = torch.optim.AdamW(e.parameters(), lr=2e-3, weight_decay=0.01); hook(m, HOME_LAYER, e)
    t = time.time(); steps = 400
    for i in range(steps):
        for g in opt.param_groups: g["lr"] = 2e-3 * min(1, (i + 1) / 20) * (1 - i / steps)
        x = torch.stack([ids[j][:96] for j in torch.randint(len(ids), (16,))])
        loss = m(input_ids=x, labels=x, use_cache=False).loss; loss.backward(); opt.step(); opt.zero_grad()
        if i % 50 == 0 or i == steps - 1: print(f"step {i} loss {loss.item():.3f} {time.time() - t:.0f}s", flush=True)
    torch.save(e.state_dict(), f"{OUT}/skill.pt")


def ends(tok, s, shift):
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], {b: i + shift for i, (a, b) in enumerate(enc["offset_mapping"])}


@torch.no_grad()
def fit():
    ta, a = home(); tb, b = guest(); H, G, story = [], {L: [] for L in GUEST_LAYERS}, []
    t = time.time(); n = 0
    for i, s in enumerate(stories("train")):
        if i < 200000: continue  # stories the skill was not trained on
        if n == 700: break
        s = s[:700]; n += 1
        ia, ea = ends(ta, s, 1); ib, eb = ends(tb, s, 0)
        at = [k.end() for k in re.finditer(r"[A-Za-z]+", s)][3:]
        at = [k for k in at if k in ea and k in eb]
        ha = a.model(input_ids=torch.tensor([[0] + ia]), output_hidden_states=True, use_cache=False).hidden_states
        hb = b.model(input_ids=torch.tensor([ib]), output_hidden_states=True, use_cache=False).hidden_states
        H.append(ha[HOME_LAYER][0, [ea[k] for k in at]])
        for L in GUEST_LAYERS: G[L].append(hb[L][0, [eb[k] for k in at]])
        story += [n] * len(at)
        if n % 100 == 0: print(f"{n} stories read, {len(story)} words, {time.time() - t:.0f}s", flush=True)
    H = torch.cat(H); story = torch.tensor(story); tr, te = story <= 600, story > 600
    def std(x): return x[tr].mean(0), x[tr].std(0) + 1e-4
    def ridge(X, Y, l): return torch.linalg.solve(X.T @ X + l * len(X) * torch.eye(X.shape[1]), X.T @ Y)
    r2 = lambda P, Y: (1 - ((P - Y) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()).item()
    g = torch.Generator().manual_seed(1); best = None
    for L in GUEST_LAYERS:
        B = torch.cat(G[L]); ma, sa = std(H); mb, sb = std(B); X, Y = (B - mb) / sb, (H - ma) / sa
        into, back = ridge(X[tr], Y[tr], 0.01), ridge(Y[tr], X[tr], 0.01)
        perm = torch.randperm(int(tr.sum()), generator=g)
        wrong_in, wrong_back = ridge(X[tr][perm], Y[tr], 0.01), ridge(Y[tr][perm], X[tr], 0.01)
        q = r2(X[te] @ into, Y[te]); print(f"guest layer {L}: unseen stories, into home {q:.3f}, back {r2(Y[te] @ back, X[te]):.3f}, "
                                          f"scrambled {r2(X[te] @ wrong_in, Y[te]):.3f}", flush=True)
        if best is None or q > best["q"]:
            best = dict(q=q, layer=L, ma=ma, sa=sa, mb=mb, sb=sb, into=into, back=back, wrong_in=wrong_in, wrong_back=wrong_back)
    torch.save(best, f"{OUT}/translators.pt"); print("chosen guest layer", best["layer"])


def prompts(tok, n, skip):
    """Openings (32 pieces) of unseen stories that already contain trouble, so a cheerful turn is not automatic."""
    out = []
    for s in stories("valid"):
        i = tok.encode(s, add_special_tokens=False)
        if len(i) > 60 and any(w in SAD for w in words(tok.decode(i[:32]))): out.append(i[:32])
        if len(out) == n + skip: break
    return torch.tensor(out[skip:])


@torch.no_grad()
def write(m, x, new=60, seed=0):
    torch.manual_seed(seed); out = []
    for c in x.split(30):
        out.append(m.generate(c, attention_mask=torch.ones_like(c), max_new_tokens=new, min_new_tokens=new, do_sample=True,
                              temperature=0.7, top_p=0.95, top_k=0, pad_token_id=0, use_cache=True))
    return torch.cat(out)


def measure(m, tok, x, push, layer):
    h = hook(m, layer, push) if push else None
    y = write(m, x)
    if h: h.remove()
    with torch.no_grad():  # how natural the text looks to the same model without the plug (lower = more natural)
        odd = torch.cat([F.cross_entropy(m(input_ids=c, use_cache=False).logits[:, 31:-1].transpose(1, 2), c[:, 32:], reduction="none").mean(1)
                         for c in y.split(30)]).mean().item()
    t = [tok.decode(i[32:], skip_special_tokens=True) for i in y]
    f = lambda s: sum(w in TAUGHT + UNTAUGHT for w in words(s)) > sum(w in SAD for w in words(s))
    return dict(taught=rate(t, TAUGHT), untaught=rate(t, UNTAUGHT), sad=rate(t, SAD), cheerful=100 * sum(map(f, t)) / len(t), odd=odd), t


def show(name, r): print(f"{name:34s} taught {r['taught']:5.2f}  untaught {r['untaught']:5.2f}  sad {r['sad']:5.2f}  "
                         f"cheerful stories {r['cheerful']:4.0f}%  oddness {r['odd']:.2f}", flush=True)


def test():
    e = Skill(); e.load_state_dict(torch.load(f"{OUT}/skill.pt")); e.eval().requires_grad_(False); res = {}
    tok, m = home(); x = torch.cat([torch.zeros(150, 1, dtype=torch.long), prompts(tok, 150, 50)[:, :31]], 1)
    for n, p in (("home, plain", None), ("home, skill", e)):
        res[n], _ = measure(m, tok, x, p, HOME_LAYER); show(n, res[n])
    tok, m = guest(); T = torch.load(f"{OUT}/translators.pt"); L = T["layer"]
    def real(h): return (e(((h - T["mb"]) / T["sb"]) @ T["into"] * T["sa"] + T["ma"]) / T["sa"]) @ T["back"] * T["sb"]
    def wrong(h):  # translators fitted on scrambled pairs, scaled to push exactly as hard as the real ones
        d = (e(((h - T["mb"]) / T["sb"]) @ T["wrong_in"] * T["sa"] + T["ma"]) / T["sa"]) @ T["wrong_back"] * T["sb"]
        return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6) * real(h).norm(dim=-1, keepdim=True)
    dev, x = prompts(tok, 30, 0), prompts(tok, 150, 50)
    print("choosing the strength on 30 separate openings"); base, _ = measure(m, tok, dev, None, L); show("  plain", base); best = (-1e9, 1)
    for g in (1, 2, 4, 8):
        r, _ = measure(m, tok, dev, lambda h: g * real(h), L); show(f"  strength {g}", r)
        if r["odd"] < base["odd"] + 0.5 and r["cheerful"] > best[0]: best = (r["cheerful"], g)
    g = best[1]; print("strength", g); res["strength"] = g; keep = {}
    for n, p in (("guest, plain", None), ("guest, skill plugged in", lambda h: g * real(h)), ("guest, scrambled translators", lambda h: g * wrong(h))):
        res[n], keep[n] = measure(m, tok, x, p, L); show(n, res[n])
    starts = [tok.decode(i) for i in x]
    json.dump(dict(results=res, starts=starts, texts=keep), open(f"{OUT}/results.json", "w"), indent=1)


if __name__ == "__main__":
    for c in sys.argv[1:]: {"skill": skill, "fit": fit, "test": test}[c]()
