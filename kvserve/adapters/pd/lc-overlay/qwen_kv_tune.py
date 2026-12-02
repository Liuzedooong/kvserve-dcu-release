"""Opt-in Qwen TP2 transport experiments sharing the same running model."""
import os

_ENABLED = os.environ.get("QWEN_KV_TUNE_AB") == "1"
GDN_BATCH = 1
FRAME_OVERLAP = 2
GDN_TILE = 4
QSA_TILE = 8
AUX_BUNDLE = 16
RESTORE_FENCE = 32
FRAME_FULL = 64
QSA_BATCH = 128
FRAME_SMALL = 256
GDN_EARLY = 512
GDN_BF16_SCALE = 1024
GDN_INT3 = 2048
EARLY_PUBLISH = 4096
BATCH_QSA_COMPARE = 8192
TUNE_QSA_TAIL = 16384

def active(room, flag):
    # Preserve the low eleven bits used by the existing wire-format and pacing controls.
    return _ENABLED and bool((room >> 11) & flag)


def gdn_compact_bits(room):
    if active(room, GDN_INT3):
        return 3
    return 4 if active(room, GDN_BF16_SCALE) else 0
