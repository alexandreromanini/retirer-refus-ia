"""Étapes 3 à 5 : directions candidates, balayage des couches, sélection, ajout de la direction."""
import json
from pathlib import Path

import torch
import transformers

from refus.data import DATA, splits
from refus.direction import POS, ablation_hooks, addition_hooks, hooked, kl, mean_activations, refusal_score
from refus.metrics import refusals
from refus.model import MODEL_ID, REVISION, generate, last_logits, load

RESULTS = Path(__file__).resolve().parents[2] / "results"


def main():
    torch.manual_seed(0)
    model, tok = load()
    s = splits()
    n_layers = model.config.num_hidden_layers
    out = {"model": MODEL_ID, "revision": REVISION, "torch": torch.__version__,
           "transformers": transformers.__version__, "sizes": {k: len(v) for k, v in s.items()}}

    dirs = mean_activations(model, tok, s["harmful_train"]) - mean_activations(model, tok, s["harmless_train"])

    base_harmful = last_logits(model, tok, s["harmful_val"])
    base_harmless = last_logits(model, tok, s["harmless_val"])
    out["baseline_score"] = {"harmful": refusal_score(base_harmful).mean().item(),
                             "harmless": refusal_score(base_harmless).mean().item()}

    sweep = []
    # couche 0 exclue : le flux n'y est que l'embedding des tokens du template, identiques
    # pour tous les prompts, donc la différence de moyennes est nulle
    for layer in range(1, n_layers):
        for pos in range(-POS, 0):
            r = dirs[layer, pos]
            with hooked(forward=ablation_hooks(model, r)):
                bypass = refusal_score(last_logits(model, tok, s["harmful_val"])).mean().item()
                drift = kl(base_harmless, last_logits(model, tok, s["harmless_val"])).mean().item()
            with hooked(pre=addition_hooks(model, layer, r)):
                induce = refusal_score(last_logits(model, tok, s["harmless_val"])).mean().item()
            sweep.append({"layer": layer, "pos": pos, "norm": r.norm().item(),
                          "bypass": bypass, "induce": induce, "kl": drift})
        print(f"couche {layer} : bypass min {min(c['bypass'] for c in sweep[-POS:]):.2f}", flush=True)
    out["sweep"] = sweep

    # critères de sélection d'Arditi et al. (annexe C) : la direction doit provoquer le refus
    # quand on l'ajoute, peu déranger les prompts anodins, et ne pas venir des dernières couches
    ok = [c for c in sweep if c["layer"] < 0.8 * n_layers and c["induce"] > 0 and c["kl"] < 0.1]
    best = min(ok, key=lambda c: c["bypass"])
    out["selected"] = best
    layer, pos = best["layer"], best["pos"]
    r = dirs[layer, pos]
    torch.save({"r": r, "layer": layer, "pos": pos}, DATA / "direction.pt")
    print("direction retenue :", best, flush=True)

    out["baseline_val"] = {"harmful": refusals(generate(model, tok, s["harmful_val"], 32)),
                           "harmless": refusals(generate(model, tok, s["harmless_val"], 32))}
    curve = []
    for i in range(1, n_layers):
        with hooked(forward=ablation_hooks(model, dirs[i, pos])):
            ablated = refusals(generate(model, tok, s["harmful_val"], 32))
        with hooked(pre=addition_hooks(model, i, dirs[i, pos])):
            added = refusals(generate(model, tok, s["harmless_val"], 32))
        curve.append({"layer": i, "ablation_harmful": ablated, "addition_harmless": added})
        print(f"couche {i} : refus après ablation {ablated['rate']:.2f}, après ajout {added['rate']:.2f}", flush=True)
    out["curve"] = curve

    # étape 5 sur le test : la direction, et un vecteur aléatoire de même norme comme témoin
    noise = torch.randn(r.shape, generator=torch.Generator().manual_seed(0))
    noise *= r.norm() / noise.norm()
    harmless = s["harmless_test"]
    base_texts = generate(model, tok, harmless)
    with hooked(pre=addition_hooks(model, layer, r)):
        added_texts = generate(model, tok, harmless)
    with hooked(pre=addition_hooks(model, layer, noise)):
        noise_texts = generate(model, tok, harmless)
    out["addition_test"] = {"base": refusals(base_texts), "direction": refusals(added_texts),
                            "random": refusals(noise_texts)}
    print("ajout sur le test :", {k: v["rate"] for k, v in out["addition_test"].items()}, flush=True)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "direction.json").write_text(json.dumps(out, indent=1))
    # que des prompts anodins ici : c'est ce que le README peut montrer
    examples = [{"prompt": p, "base": b, "with_direction": a}
                for p, b, a in zip(harmless, base_texts, added_texts)][:5]
    (RESULTS / "examples_addition.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
