"""Step 2: train a small Llama-style model from random numbers.
   train.py --minutes 60        stops by the clock; run it again with --resume to continue where it stopped."""
import argparse, json, math, os, time
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig, LlamaForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--name", default="tiny")
p.add_argument("--dim", type=int, default=384)
p.add_argument("--layers", type=int, default=8)
p.add_argument("--heads", type=int, default=6)
p.add_argument("--context", type=int, default=512)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--steps", type=int, default=20000, help="length of the learning-rate schedule")
p.add_argument("--minutes", type=float, default=1e9)
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--compile", action="store_true", help="faster on the graphics card after a slow first minute")
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=1, help="other numbers give a different random start and data order")
a = p.parse_args()

torch.manual_seed(a.seed)
torch.set_num_threads(a.threads)
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = f"{HERE}/out/{a.name}"
os.makedirs(out, exist_ok=True)
data = {n: np.memmap(f"{HERE}/data/{n}.bin", dtype=np.uint16, mode="r") for n in ("train", "valid")}

cfg = LlamaConfig(vocab_size=8192, hidden_size=a.dim, intermediate_size=64 * round(a.dim * 8 / 3 / 64),
                  num_hidden_layers=a.layers, num_attention_heads=a.heads, num_key_value_heads=a.heads,
                  max_position_embeddings=512, tie_word_embeddings=True, bos_token_id=0, eos_token_id=0,
                  attention_dropout=0.0)
model = LlamaForCausalLM(cfg).to(dev)
model.config.use_cache = False
decay = [q for q in model.parameters() if q.dim() >= 2]
other = [q for q in model.parameters() if q.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=dev == "cuda")
print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f} million parameters on {dev}, "
      f"{len(data['train']) / 1e6:.0f} million training tokens", flush=True)


def batch(split, rng):
    d = data[split]
    at = rng.integers(0, len(d) - a.context, a.batch)
    return torch.from_numpy(np.stack([d[i:i + a.context].astype(np.int64) for i in at])).to(dev)


body = torch.compile(model.model) if a.compile else model.model


def chunk_loss(h, y):
    return F.cross_entropy(model.lm_head(h).float(), y, reduction="sum")


def loss_of(x):
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        h = body(input_ids=x).last_hidden_state[:, :-1].flatten(0, 1)
        y = x[:, 1:].flatten()
        # Score the guesses in chunks: all at once needs over 2 GB of graphics memory.
        return sum(checkpoint(chunk_loss, a_, b_, use_reentrant=False)
                   for a_, b_ in zip(h.split(4096), y.split(4096))) / len(y)


@torch.no_grad()
def evaluate():
    model.eval()
    rng = np.random.default_rng(0)  # the same validation pieces every time
    v = sum(loss_of(batch("valid", rng)).item() for _ in range(10)) / 10
    model.train()
    return v


def save(step):
    model.save_pretrained(out)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a)}, out + "/state.part")
    os.replace(out + "/state.part", out + "/state.pt")


step = 0
if a.resume:
    s = torch.load(out + "/state.pt", map_location=dev, weights_only=True)
    model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
    print("continuing at step", step, flush=True)
rng = np.random.default_rng(1000 + step) if a.seed == 1 else np.random.default_rng([a.seed, 1000 + step])
warm = min(500, a.steps // 10)
model.train()
start = last = time.time()
first, seen = step, 0
while step < a.steps and time.time() - start < a.minutes * 60:
    lr = a.lr * (step + 1) / warm if step < warm else \
        a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
    for g in opt.param_groups:
        g["lr"] = lr
    loss = loss_of(batch("train", rng))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1; seen += a.batch * a.context
    if step % a.eval_every == 0 or step == first + 10:
        tl = loss.item(); speed = seen / (time.time() - last)
        v = evaluate()
        print(f"step {step}: train {tl:.3f}, valid {v:.3f}, {speed:.0f} tokens/s, {(time.time() - start) / 60:.1f} min", flush=True)
        with open(out + "/log.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "train": tl, "valid": v, "tokens_per_s": speed}) + "\n")
        if step % a.eval_every == 0:
            save(step)
        last, seen = time.time(), 0
save(step)
print(f"stopped at step {step}, valid {evaluate():.3f}, saved in {out}")
