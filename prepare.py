"""Step 1: learn a tokenizer from the stories, then turn all text into numbers (data/train.bin, data/valid.bin)."""
import os
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

HERE = os.path.dirname(os.path.abspath(__file__))
END, VOCAB = "<|endoftext|>", 8192


def stories(name, max_bytes=None):
    """One story at a time, so the 2 GB file never has to fit in memory."""
    part, seen = [], 0
    with open(f"{HERE}/data/TinyStoriesV2-GPT4-{name}.txt", encoding="utf-8", errors="replace") as f:
        for line in f:
            seen += len(line)
            if line.strip() == END:
                text = "".join(part).strip()
                part = []
                if text:
                    yield text
                if max_bytes and seen > max_bytes:
                    return
            else:
                part.append(line)
    if "".join(part).strip():
        yield "".join(part).strip()


def make_tokenizer():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(stories("train", 200_000_000), trainers.BpeTrainer(
        vocab_size=VOCAB, special_tokens=[END], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    PreTrainedTokenizerFast(tokenizer_object=tok, bos_token=END, eos_token=END,
                            model_max_length=512).save_pretrained(f"{HERE}/out/tokenizer")
    return tok


def encode(tok, name):
    end, total, batch = tok.token_to_id(END), 0, []
    path = f"{HERE}/data/{name}.bin"
    with open(path + ".part", "wb") as out:
        def flush():
            nonlocal total
            for e in tok.encode_batch(batch):
                ids = np.array(e.ids + [end], dtype=np.uint16)
                ids.tofile(out)
                total += len(ids)
            batch.clear()
        for s in stories(name):
            batch.append(s)
            if len(batch) == 5000:
                flush()
        flush()
    os.replace(path + ".part", path)
    print(f"{name}: {total / 1e6:.1f} million tokens", flush=True)


if __name__ == "__main__":
    tok = make_tokenizer()
    print("tokenizer:", tok.get_vocab_size(), "tokens", flush=True)
    encode(tok, "valid")
    encode(tok, "train")
