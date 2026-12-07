"""M4 起使用的 Pointer 输出头，将动作类型概率与实体条件概率映射到原动作词表。"""
import math
import torch
from torch import nn
from .entity_encoder import EntityTransformer
from .transformer import Transformer


def entity_memory(encoded, ids, valid):
    """按实体 ID 从 [B, S, D] 收集 [B, 10, D] 候选。返回原 memory、候选向量和 [B, 10] 存在掩码。"""
    selection = ids[:, None].eq(torch.arange(1, 11, device=ids.device)[None, :, None]) & valid[:, None]
    return encoded, selection.to(encoded.dtype) @ encoded, selection.any(-1)


class PointerActionHead(nn.Module):
    """输出 MOVE、GRASP、RELEASE、RETURN 和 EOS 的类型分布及有效实体的条件分布。"""
    def __init__(self, d_model):
        super().__init__()
        self.action_type = nn.Linear(d_model, 5)
        self.move_query = nn.Linear(d_model, d_model)
        self.grasp_query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)

    def forward(self, hidden, entities, present, return_details=False):
        # entities [B,10,D]: object_0..5, container_0..3, not learned ID classifiers.
        """hidden 为 [B, T, D]，entities 为 [B, 10, D]。返回 [B, T, 21] 联合对数概率。"""
        keys = self.key(entities)
        conditionals = []
        available = []
        for query, allowed in ((self.move_query, present), (self.grasp_query, present[:, :6])):
            scores = query(hidden) @ keys[:, :allowed.size(1)].transpose(-2, -1)
            scores = scores / math.sqrt(hidden.size(-1))
            available.append(allowed.any(-1))
            scores = scores.masked_fill(~allowed[:, None], -torch.inf)
            scores = scores.masked_fill(~available[-1][:, None, None], 0)
            logp = scores.log_softmax(-1).masked_fill(~allowed[:, None], -torch.inf)
            conditionals.append(logp)
        types = self.action_type(hidden)
        type_mask = torch.stack([available[0], available[1], *[torch.ones_like(available[0])]*3], -1)
        types = types.masked_fill(~type_mask[:, None], -torch.inf).log_softmax(-1)
        reserved = hidden.new_full((*hidden.shape[:2], 2), -torch.inf)
        logp = torch.cat([reserved, types[..., :1]+conditionals[0],
                         types[..., 1:2]+conditionals[1], types[..., 2:]], -1)
        if return_details:
            return logp, {'type_log_probs': types, 'move_log_probs': conditionals[0],
                          'grasp_log_probs': conditionals[1], 'present': present}
        return logp


class PointerTransformer(EntityTransformer):
    """共享实体 Encoder 和原 Decoder，通过 Identity 保留 Decoder 隐状态，再交给 Pointer。"""
    returns_log_probs = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.output = nn.Identity()  # Reuse parent decoder to obtain its hidden states.
        self.pointer = PointerActionHead(self.d_model)

    def encode(self, src_ids, src_padding_mask=None, need_weights=False):
        encoded, weights = super().encode(src_ids, src_padding_mask, need_weights)
        ids, types = src_ids[..., 2].long(), src_ids[..., 1].long()
        valid = (types == 3) | (types == 4)
        if src_padding_mask is not None:
            valid &= ~src_padding_mask
        return entity_memory(encoded, ids, valid), weights

    def decode(self, decoder_input_ids, memory, src_padding_mask=None,
               target_padding_mask=None, need_weights=False):
        encoded, entities, present = memory
        hidden, weights = Transformer.decode(self, decoder_input_ids, encoded, src_padding_mask,
                                          target_padding_mask, need_weights)
        return self.pointer_output(hidden, entities, present, weights, need_weights)

    def pointer_output(self, hidden, entities, present, weights, need_weights):
        return self.pointer(hidden, entities, present), weights


class SequencePointerTransformer(Transformer):
    """M4-A 使用 M2 原始序列，在显式实体定义位置取出上下文向量并交给 Pointer。"""
    returns_log_probs = True
    decode = PointerTransformer.decode
    pointer_output = PointerTransformer.pointer_output

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.output = nn.Identity()
        self.pointer = PointerActionHead(self.d_model)

    def encode(self, src_ids, src_padding_mask=None, need_weights=False):
        encoded, weights = super().encode(src_ids[..., 0], src_padding_mask, need_weights)
        ids = src_ids[..., 1]
        valid = ids.ne(0)
        if src_padding_mask is not None:
            valid &= ~src_padding_mask
        return entity_memory(encoded, ids, valid), weights
