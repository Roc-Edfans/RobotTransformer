"""M5 双分支编码。语言和实体分别编码，再进行单向或双向的手写交叉注意力。"""
import torch
from torch import nn

from .pointer import PointerTransformer, entity_memory
from .transformer import EncoderLayer, MultiHeadAttention


def compact(rows, positions, valid):
    """将同类 token 按原顺序收集到 [B, L分支, D]，同时返回该分支的 padding 与原索引。"""
    length = int(valid.sum(dim=1).max())
    indices = torch.where(valid, positions, positions + valid.size(1)).argsort(dim=1)[:, :length]
    padding = ~valid.gather(1, indices)
    return rows.gather(1, indices.unsqueeze(-1).expand(-1, -1, rows.size(-1))), padding, indices


class DualBranchTransformer(PointerTransformer):
    """语言和实体层分别持有参数。分支融合后的 memory 供 Decoder 使用，实体部分供 Pointer 使用。"""
    def __init__(self, src_vocab_size, tgt_vocab_size=21, d_model=64, nhead=4,
                 language_encoder_layers=1, entity_encoder_layers=1, decoder_layers=2,
                 dim_feedforward=128, dropout=0.1, bidirectional=False):
        super().__init__(src_vocab_size, tgt_vocab_size, d_model, nhead, 0,
                         decoder_layers, dim_feedforward, dropout)
        del self.encoder
        args = (d_model, nhead, dim_feedforward, dropout)
        self.language_encoder = nn.ModuleList(EncoderLayer(*args) for _ in range(language_encoder_layers))
        self.entity_encoder = nn.ModuleList(EncoderLayer(*args) for _ in range(entity_encoder_layers))
        self.language_to_entity = MultiHeadAttention(d_model, nhead, dropout)
        self.language_norm = nn.LayerNorm(d_model)
        self.entity_to_language = MultiHeadAttention(d_model, nhead, dropout) if bidirectional else None
        self.entity_norm = nn.LayerNorm(d_model) if bidirectional else None
        self.fusion_dropout = nn.Dropout(dropout)

    def encode(self, src_ids, src_padding_mask=None, need_weights=False):
        """从包含两类行的输入得到语言/实体融合 memory，以及按实体编号收集的 Pointer 候选。"""
        if src_padding_mask is None:
            src_padding_mask = src_ids.eq(0).all(dim=-1)
        valid = ~src_padding_mask & src_ids.ne(0).any(dim=-1)
        is_entity = src_ids[..., 1].ne(0)
        positions = torch.arange(src_ids.size(1), device=src_ids.device)
        # Position before gathering to retain M4-B's absolute sinusoidal indices.
        embedded = self.embed_source(src_ids.masked_fill(~valid[..., None], 0))
        language, language_pad, _ = compact(embedded, positions, valid & ~is_entity)
        entities, entity_pad, entity_rows = compact(embedded, positions, valid & is_entity)
        language_weights, entity_weights = [], []
        for layer in self.language_encoder:
            language, weights = layer(language, language_pad, need_weights)
            if need_weights:
                language_weights.append(weights.masked_fill(language_pad[:, None, :, None], 0))
        for layer in self.entity_encoder:
            entities, weights = layer(entities, entity_pad, need_weights)
            if need_weights:
                entity_weights.append(weights.masked_fill(entity_pad[:, None, :, None], 0))

        context, language_cross = self.language_to_entity(
            language, entities, entities, key_padding_mask=entity_pad, need_weights=need_weights)
        fused_language = self.language_norm(language + self.fusion_dropout(context))
        fused_entities, entity_cross = entities, None
        if self.entity_to_language is not None:
            context, entity_cross = self.entity_to_language(
                entities, language, language, key_padding_mask=language_pad, need_weights=need_weights)
            fused_entities = self.entity_norm(entities + self.fusion_dropout(context))

        fused_language = fused_language.masked_fill(language_pad[..., None], 0)
        fused_entities = fused_entities.masked_fill(entity_pad[..., None], 0)
        memory = torch.cat((fused_language, fused_entities), dim=1)
        memory_pad = torch.cat((language_pad, entity_pad), dim=1)
        ids = src_ids[..., 2].long().gather(1, entity_rows)
        kinds = src_ids[..., 1].gather(1, entity_rows)
        _, candidates, present = entity_memory(fused_entities, ids, ~entity_pad & ((kinds == 3) | (kinds == 4)))
        details = None
        if need_weights:
            details = {"language_self": language_weights, "entity_self": entity_weights,
                       "language_to_entity": language_cross.masked_fill(language_pad[:, None, :, None], 0),
                       "entity_to_language": (entity_cross.masked_fill(entity_pad[:, None, :, None], 0)
                                              if entity_cross is not None else None),
                       "memory_padding_mask": memory_pad}
        return ((memory, candidates, present), memory_pad), details

    def decode(self, decoder_input_ids, memory, src_padding_mask=None,
               target_padding_mask=None, need_weights=False):
        pointer_memory, memory_pad = memory
        return super().decode(decoder_input_ids, pointer_memory, memory_pad, target_padding_mask, need_weights)

    def pointer_output(self, hidden, entities, present, weights, need_weights):
        if need_weights:
            log_probs, details = self.pointer(hidden, entities, present, return_details=True)
            return log_probs, {"attention": weights, "pointer": details}
        return super().pointer_output(hidden, entities, present, weights, need_weights)
