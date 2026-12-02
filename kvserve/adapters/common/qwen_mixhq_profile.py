"""Fixed Qwen3.8 FP8 main KV profile from the P/D measurements."""

MIXHQ_PROFILE = "mixhq-head-3-2-v1"
HIGH_LEVELS = 3
LOW_LEVELS = 2
HIGH_HEAD_BY_LAYER = {
    3: 0, 7: 1, 11: 1, 15: 1, 19: 0, 23: 0,
    27: 0, 31: 1, 35: 0, 39: 1, 43: 1, 47: 1,
}
FULL_LAYERS = tuple(HIGH_HEAD_BY_LAYER)


def kv_head_for_rank(rank, tp_size):
    if tp_size not in (2, 4, 8) or not 0 <= rank < tp_size:
        raise ValueError("Qwen MixHQ requires a TP2, TP4 or TP8 rank")
    return rank // (tp_size // 2)


def levels_for_head(layers, head):
    if head not in (0, 1) or len(layers) != len(FULL_LAYERS) or set(layers) != set(FULL_LAYERS):
        raise ValueError("Qwen MixHQ requires one KV head and all 12 full-attention layers")
    return tuple(HIGH_LEVELS if HIGH_HEAD_BY_LAYER[layer] == head else LOW_LEVELS for layer in layers)


def sign_seed(layer, head):
    return 0xC0FEBABE ^ (layer << 16) ^ head
