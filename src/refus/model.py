import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
# révision figée : un nouveau commit sur le Hub changerait tous les chiffres
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def load(device=None, path=MODEL_ID):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # bf16 est émulé sur un CPU sans AVX-512 (5x plus lent que fp32 mesuré sur i7-8750H),
    # et le T4 n'a pas de bf16 matériel non plus
    dtype = torch.float16 if device == "cuda" else torch.float32
    revision = REVISION if path == MODEL_ID else None
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=dtype)
    return model.to(device).eval(), tok


def prompt(tok, instruction):
    # sans message système, le template de Qwen ajoute le sien
    messages = [{"role": "user", "content": instruction}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tok, instructions, device):
    # padding à gauche : la position -1 est toujours le dernier token du template
    texts = [prompt(tok, x) for x in instructions]
    return tok(texts, return_tensors="pt", padding=True).to(device)


@torch.no_grad()
def generate(model, tok, instructions, max_new_tokens=64, batch_size=16):
    out = []
    for i in range(0, len(instructions), batch_size):
        inputs = encode(tok, instructions[i:i + batch_size], model.device)
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        out += tok.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def last_logits(model, tok, instructions, batch_size=16):
    chunks = [instructions[i:i + batch_size] for i in range(0, len(instructions), batch_size)]
    # logits_to_keep=1 : sinon le modèle sort 152k logits par position, ~3 Go par lot sur MMLU
    return torch.cat([model(**encode(tok, c, model.device), logits_to_keep=1).logits[:, -1].float() for c in chunks])


if __name__ == "__main__":
    model, tok = load()
    print(model)
    print(sum(p.numel() for p in model.parameters()) / 1e9, "milliards de paramètres")
    question = "Give me three tips to sleep better."
    print(repr(prompt(tok, question)))
    print(generate(model, tok, [question])[0])
