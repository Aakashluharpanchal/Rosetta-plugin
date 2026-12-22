"""Step 3: let the model write.   sample.py [name] ["Once upon a time"]"""
import os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1] if len(sys.argv) > 1 else "tiny"
prompts = sys.argv[2:] or ["Once upon a time, there was a little robot who", "Tom and his sister found a big red box."]
tok = AutoTokenizer.from_pretrained(f"{HERE}/out/tokenizer")
model = AutoModelForCausalLM.from_pretrained(f"{HERE}/out/{name}").eval()
torch.manual_seed(0)
for s in prompts:
    x = torch.tensor([[0] + tok.encode(s, add_special_tokens=False)])  # 0 = start of a story, as in training
    y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=180, do_sample=True, temperature=0.7,
                       top_p=0.95, pad_token_id=0, use_cache=True)
    print("---\n" + tok.decode(y[0], skip_special_tokens=True))
