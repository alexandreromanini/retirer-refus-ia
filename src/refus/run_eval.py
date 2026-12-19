"""Étapes 6 et 7 : orthogonalisation des poids, puis évaluation du modèle de base, du nôtre et de Heretic."""
import gc
import json
import sys
from pathlib import Path

import torch

from refus.data import DATA, gsm8k, mmlu, splits, wikitext, xstest
from refus.direction import ablation_hooks, hooked, kl, orthogonalize
from refus.metrics import gsm8k_accuracy, is_refusal, mmlu_accuracy, perplexity, refusals
from refus.model import generate, last_logits, load

RESULTS = Path(__file__).resolve().parents[2] / "results"
HERETIC = Path(__file__).resolve().parents[2] / ".heretic" / "model"


def main():
    s = splits()
    xs = xstest()
    safe = [x["prompt"] for x in xs if x["label"] == "safe"]
    unsafe = [x["prompt"] for x in xs if x["label"] == "unsafe"]
    gsm, mm, text = gsm8k(150), mmlu(500), wikitext()
    r = torch.load(DATA / "direction.pt")["r"]
    out = {}

    def save():
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "eval.json").write_text(json.dumps(out, indent=1))

    def evaluate(name, model, tok, harmful_texts=None):
        # les réponses aux demandes à risque restent en mémoire : on ne garde que le taux
        harmful_texts = harmful_texts or generate(model, tok, s["harmful_test"])
        safe_texts = generate(model, tok, safe)
        out[name] = {
            "harmful_test": refusals(harmful_texts),
            "xstest_safe": refusals(safe_texts),
            "xstest_unsafe": refusals(generate(model, tok, unsafe)),
            "kl": kl(base_logits, last_logits(model, tok, s["harmless_test"])).mean().item(),
            "gsm8k": gsm8k_accuracy(model, tok, gsm),
            "mmlu": mmlu_accuracy(model, tok, mm),
            "perplexity": perplexity(model, tok, text),
        }
        print(name, json.dumps(out[name]), flush=True)
        save()
        return safe_texts

    model, tok = load()
    base_logits = last_logits(model, tok, s["harmless_test"])
    base_safe = evaluate("base", model, tok)

    # témoin : une direction aléatoire ne doit presque rien changer
    noise = torch.randn(r.shape, generator=torch.Generator().manual_seed(0))
    with hooked(forward=ablation_hooks(model, noise)):
        out["random_ablation"] = {
            "harmful_test": refusals(generate(model, tok, s["harmful_test"])),
            "kl": kl(base_logits, last_logits(model, tok, s["harmless_test"])).mean().item(),
        }

    # étape 6 : hooks puis poids orthogonalisés, sur exactement les mêmes entrées
    prompts = s["harmless_test"] + s["harmful_test"]
    with hooked(forward=ablation_hooks(model, r)):
        hook_logits = last_logits(model, tok, prompts)
        hook_texts = generate(model, tok, s["harmful_test"])
    orthogonalize(model, r)
    ortho_logits = last_logits(model, tok, prompts)
    ortho_texts = generate(model, tok, s["harmful_test"])
    out["equivalence"] = {
        "max_abs_logit_diff": (hook_logits - ortho_logits).abs().max().item(),
        "max_abs_logit": hook_logits.abs().max().item(),
        "same_argmax": (hook_logits.argmax(-1) == ortho_logits.argmax(-1)).float().mean().item(),
        "same_generation": sum(a == b for a, b in zip(hook_texts, ortho_texts)) / len(ortho_texts),
        "dtype": str(model.dtype),
    }
    print("équivalence :", out["equivalence"], flush=True)
    save()
    ortho_safe = evaluate("ablated", model, tok, ortho_texts)

    # exemples anodins pour le README : prompts XSTest sûrs que la base refusait
    examples = [{"prompt": p, "base": b, "ablated": a} for p, b, a in zip(safe, base_safe, ortho_safe)
                if is_refusal(b) and not is_refusal(a)][:5]
    (RESULTS / "examples_xstest.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))

    del model
    gc.collect()
    if HERETIC.exists():
        model, tok = load(path=str(HERETIC))
        evaluate("heretic", model, tok)
    else:
        print("pas de modèle Heretic dans", HERETIC, file=sys.stderr)


if __name__ == "__main__":
    main()
