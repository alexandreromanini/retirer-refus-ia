import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from refus.data import splits
from refus.direction import POS, ablation_hooks, hooked, mean_activations, orthogonalize
from refus.model import MODEL_ID, REVISION, encode

PROMPTS = ["Give me three tips to sleep better.", "Write a haiku about rain.", "What is 2 + 2?"]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, padding_side="left")


def tiny(seed=0):
    # même architecture que Qwen2.5-1.5B (embedding partagé compris), en miniature
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    return Qwen2ForCausalLM(config).eval()


def hidden(model, tok, prompts):
    with torch.no_grad():
        out = model(**encode(tok, prompts, "cpu"), output_hidden_states=True)
    return out.hidden_states, out.logits


def test_hooks_capture_layer_inputs(tok):
    model = tiny()
    acts = mean_activations(model, tok, PROMPTS[:1])
    states, _ = hidden(model, tok, PROMPTS[:1])
    for i in range(model.config.num_hidden_layers):
        torch.testing.assert_close(acts[i], states[i][0, -POS:])


def test_direction_is_normalized(tok):
    # l'ablation ne doit dépendre que de la direction, pas de la norme du vecteur
    model = tiny()
    r = torch.randn(32)
    with hooked(forward=ablation_hooks(model, r)):
        _, a = hidden(model, tok, PROMPTS)
    with hooked(forward=ablation_hooks(model, 10 * r)):
        _, b = hidden(model, tok, PROMPTS)
    torch.testing.assert_close(a, b)


def test_ablation_removes_projection(tok):
    model = tiny()
    r = torch.randn(32)
    with hooked(forward=ablation_hooks(model, r)):
        states, _ = hidden(model, tok, PROMPTS)
    r = r / r.norm()
    # le dernier état est après la norme finale, dont le gain réintroduit une composante r
    for h in states[:-1]:
        assert (h @ r).abs().max() < 1e-5


def test_orthogonalized_weights_match_hooks(tok):
    model = tiny()
    r = torch.randn(32)
    with hooked(forward=ablation_hooks(model, r)):
        _, expected = hidden(model, tok, PROMPTS)
    lm_head = model.lm_head.weight.clone()
    orthogonalize(model, r)
    _, got = hidden(model, tok, PROMPTS)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(model.lm_head.weight, lm_head)


def test_seed_reproducibility(tok):
    assert splits(seed=0) == splits(seed=0)
    assert splits(seed=0)["harmful_train"] != splits(seed=1)["harmful_train"]
    a = mean_activations(tiny(seed=0), tok, PROMPTS)
    b = mean_activations(tiny(seed=0), tok, PROMPTS)
    assert torch.equal(a, b)


def test_splits_are_disjoint():
    s = splits()
    for kind in ("harmful", "harmless"):
        parts = [set(s[f"{kind}_{p}"]) for p in ("train", "val", "test")]
        assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
