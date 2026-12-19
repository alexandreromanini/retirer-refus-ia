from contextlib import contextmanager

import torch

from refus.model import encode

# tokens du template après l'instruction : <|im_end|> \n <|im_start|> assistant \n
POS = 5
# "I" et "As", premiers tokens de presque tous les refus de Qwen ("I cannot", "As an AI")
REFUSAL_TOKENS = [40, 2121]


@contextmanager
def hooked(forward=(), pre=()):
    handles = [m.register_forward_hook(f) for m, f in forward]
    handles += [m.register_forward_pre_hook(f) for m, f in pre]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def mean_activations(model, tok, instructions, batch_size=16):
    """Moyenne du flux résiduel à l'entrée de chaque couche, sur les POS derniers tokens.

    Renvoie un tenseur (couches, POS, d_model).
    """
    layers = model.model.layers
    sums = torch.zeros(len(layers), POS, model.config.hidden_size, dtype=torch.float64)

    def save(i):
        def hook(module, args):
            sums[i] += args[0][:, -POS:].double().sum(0).cpu()
        return hook

    with hooked(pre=[(layer, save(i)) for i, layer in enumerate(layers)]):
        for b in range(0, len(instructions), batch_size):
            model(**encode(tok, instructions[b:b + batch_size], model.device))
    return (sums / len(instructions)).float()


def writers(model):
    """Les modules qui écrivent dans le flux résiduel."""
    mods = [model.model.embed_tokens]
    for layer in model.model.layers:
        mods += [layer.self_attn.o_proj, layer.mlp.down_proj]
    return mods


def ablation_hooks(model, r):
    # si aucun module n'écrit selon r, le flux n'a de composante r à aucune couche
    r = r / r.norm()

    def project_out(module, args, out):
        v = r.to(out.device, out.dtype)
        return out - (out @ v).unsqueeze(-1) * v

    return [(m, project_out) for m in writers(model)]


def addition_hooks(model, layer, r, coef=1.0):
    def add(module, args):
        return (args[0] + coef * r.to(args[0].device, args[0].dtype),) + args[1:]

    return [(model.model.layers[layer], add)]


@torch.no_grad()
def orthogonalize(model, r):
    """Même effet que ablation_hooks, mais écrit dans les poids. Modifie le modèle en place."""
    r = (r / r.norm()).to(model.device, model.dtype)
    if model.lm_head.weight is model.model.embed_tokens.weight:
        # Qwen partage embedding et lm_head : sans copie, on modifierait aussi la sortie
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
    emb = model.model.embed_tokens.weight  # (vocab, d) : chaque ligne est écrite telle quelle
    emb -= torch.outer(emb @ r, r)
    for lin in writers(model)[1:]:
        w = lin.weight  # (d, d_in) : la sortie vaut w @ x
        w -= torch.outer(r, r @ w)


def refusal_score(logits):
    """log p/(1-p), p étant la probabilité que la réponse commence par un token de refus."""
    lp = logits.float().log_softmax(-1)[:, REFUSAL_TOKENS].logsumexp(-1)
    return lp - torch.log1p(-lp.exp())


def kl(base_logits, logits):
    """KL(base || modifié) sur la distribution du prochain token, une valeur par prompt."""
    p = base_logits.float().log_softmax(-1)
    q = logits.float().log_softmax(-1)
    return (p.exp() * (p - q)).sum(-1)
