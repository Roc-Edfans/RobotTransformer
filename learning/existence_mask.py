"""Evaluation-only structural support control for the fixed classifiers."""
import torch
from .tokenizer import Tokenizer


def apply_existence_mask(model, tokenizer):
    """Wrap a newly loaded model; use only definition metadata, never task labels."""
    if getattr(model, 'returns_log_probs', False):
        raise ValueError('Pointer models already enforce candidate support')
    sequence = tokenizer.architecture == 'm2'
    tokenizer = Tokenizer(tokenizer.tokens, 'm4a' if sequence else tokenizer.architecture)
    original_encode, original_decode = model.encode, model.decode
    cache = {}

    def encode(src, src_padding_mask=None, need_weights=False):
        memory, weights = original_encode(src[..., 0] if sequence else src, src_padding_mask, need_weights)
        ids = src[..., 1] if sequence else src[..., 2].long()
        valid = ids.ne(0) if sequence else ((src[..., 1] == 3) | (src[..., 1] == 4))
        if src_padding_mask is not None:
            valid &= ~src_padding_mask
        present = (ids[:, None] == torch.arange(1, 11, device=src.device)[None, :, None]) & valid[:, None]
        present = present.any(-1)
        cache['allowed'] = torch.cat([torch.zeros_like(present[:, :2]), present, present[:, :6],
                                      torch.ones_like(present[:, :3])], -1)
        return memory, weights

    def decode(*args, **kwargs):
        logits, weights = original_decode(*args, **kwargs)
        return logits.masked_fill(~cache['allowed'][:, None], -torch.inf), weights

    model.encode, model.decode = encode, decode
    return tokenizer
