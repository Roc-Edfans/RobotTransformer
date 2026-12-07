"""手写 Transformer 的嵌入、注意力、编码器、解码器与无约束贪心解码。张量以批次为第一维。"""
import math
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """生成固定正弦位置编码。输入与输出均为 [B, L, D]，依次表示批次、序列、模型维度。"""
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 偶数维用 sin，奇数维用 cos。每次按实际序列长度生成。
        position = torch.arange(x.size(1), device=x.device, dtype=x.dtype)[:, None]
        frequency = torch.exp(torch.arange(0, self.d_model, 2, device=x.device,
                                          dtype=x.dtype) * (-math.log(10000) / self.d_model))
        angles = position * frequency
        pe = torch.zeros(x.size(1), self.d_model, device=x.device, dtype=x.dtype)
        pe[:, 0::2], pe[:, 1::2] = angles.sin(), angles[:, :self.d_model // 2].cos()
        return self.dropout(x + pe[None])


class MultiHeadAttention(nn.Module):
    """将查询、键、值投影到 H 个头，分别聚合，再拼回模型维度 D。"""
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model must be divisible by nhead")
        self.nhead, self.head_dim = nhead, d_model // nhead
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(d_model, d_model) for _ in range(3))
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None,
                need_weights=False):
        """接收 Q [B, Lq, D] 与 K/V [B, Lk, D]。返回 [B, Lq, D] 和可选的 [B, H, Lq, Lk] 权重。"""
        b, lq, d = query.shape
        lk = key.size(1)
        if key.shape != value.shape or key.size(0) != b or key.size(2) != d:
            raise ValueError("K/V must match; Q/K batch and feature dimensions must match")
        def split(x):
            return x.reshape(b, -1, self.nhead, self.head_dim).transpose(1, 2)
        # 每头的 Q 和 K 转置相乘，按头维度缩放。分数矩阵为 [B, H, Lq, Lk]。
        q, k, v = split(self.q_proj(query)), split(self.k_proj(key)), split(self.v_proj(value))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # 因果 Mask [Lq, Lk] 与键 Padding Mask [B, 1, 1, Lk] 广播到分数矩阵。
        blocked = None
        if attn_mask is not None:
            if attn_mask.dtype != torch.bool or attn_mask.shape != (lq, lk):
                raise ValueError("attn_mask must be bool [Lq,Lk]")
            blocked = attn_mask[None, None]
        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool or key_padding_mask.shape != (b, lk):
                raise ValueError("key_padding_mask must be bool [B,Lk]")
            padding = key_padding_mask[:, None, None, :]
            blocked = padding if blocked is None else blocked | padding
        if blocked is not None:
            scores = scores.masked_fill(blocked, -torch.inf)
            # 整行被屏蔽时先用零避免 softmax 产生 NaN，再将对应概率全部置零。
            scores = scores.masked_fill(blocked.all(dim=-1, keepdim=True), 0)
        weights = torch.softmax(scores, dim=-1)
        if blocked is not None:
            weights = weights.masked_fill(blocked, 0)
        attended = torch.matmul(self.dropout(weights), v)
        joined = attended.transpose(1, 2).contiguous().reshape(b, lq, d)
        output = self.out_proj(joined)
        # 诊断使用 dropout 前的各头概率。
        return output, weights if need_weights else None


class FeedForward(nn.Module):
    """每个位置独立经过 D → Dff → D 的两层 MLP，中间使用 ReLU 和 Dropout。"""
    def __init__(self, d_model, dim_feedforward, dropout):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """自注意力与逐位置前馈。每个子层采用 LayerNorm(x + Dropout(子层输出))。"""
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None, need_weights=False):
        attended, weights = self.attention(x, x, x, key_padding_mask=padding_mask,
                                           need_weights=need_weights)
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x, weights


class DecoderLayer(nn.Module):
    """先用因果自注意力读取动作前缀，再以动作作 Q、Encoder memory 作 K/V，最后应用前馈。"""
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attention = MultiHeadAttention(d_model, nhead, dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(d_model) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, causal_mask, padding_mask=None,
                memory_padding_mask=None, need_weights=False):
        attended, self_weights = self.self_attention(x, x, x, causal_mask, padding_mask, need_weights)
        x = self.norm1(x + self.dropout(attended))
        attended, cross_weights = self.cross_attention(x, memory, memory,
                          key_padding_mask=memory_padding_mask, need_weights=need_weights)
        x = self.norm2(x + self.dropout(attended))
        x = self.norm3(x + self.dropout(self.ffn(x)))
        return x, (self_weights, cross_weights) if need_weights else None


class Transformer(nn.Module):
    """M2 的共享实现。源词和动作分别嵌入，二者沿用相同的正弦位置编码。模型子类复用 Decoder。"""
    def __init__(self, src_vocab_size, tgt_vocab_size=21, d_model=64, nhead=4,
                 encoder_layers=2, decoder_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.position = PositionalEncoding(d_model, dropout)
        args = (d_model, nhead, dim_feedforward, dropout)
        self.encoder = nn.ModuleList([EncoderLayer(*args) for _ in range(encoder_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(*args) for _ in range(decoder_layers)])
        self.output = nn.Linear(d_model, tgt_vocab_size)

    @staticmethod
    def causal_mask(length, device=None):
        """返回 [T, T] 上三角掩码，True 表示当前位置禁止读取未来动作。"""
        return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)

    def encode(self, src_ids, src_padding_mask=None, need_weights=False):
        """将源编号 [B, S] 编码为 memory [B, S, D]。"""
        x = self.position(self.src_embedding(src_ids) * math.sqrt(self.d_model))
        weights = [] if need_weights else None
        for layer in self.encoder:
            x, w = layer(x, src_padding_mask, need_weights)
            if need_weights:
                weights.append(w)
        return x, weights

    def decode(self, decoder_input_ids, memory, src_padding_mask=None,
               target_padding_mask=None, need_weights=False):
        """将动作前缀 [B, T] 和源 memory 映射到 [B, T, V]，V 为动作词表大小。"""
        x = self.position(self.tgt_embedding(decoder_input_ids) * math.sqrt(self.d_model))
        mask = self.causal_mask(x.size(1), x.device)
        weights = [] if need_weights else None
        for layer in self.decoder:
            x, w = layer(x, memory, mask, target_padding_mask, src_padding_mask, need_weights)
            if need_weights:
                weights.append(w)
        return self.output(x), weights

    def forward(self, src_ids, decoder_input_ids, src_padding_mask=None,
                target_padding_mask=None, need_weights=False):
        memory, encoder_weights = self.encode(src_ids, src_padding_mask, need_weights)
        logits, decoder_weights = self.decode(decoder_input_ids, memory, src_padding_mask,
                                              target_padding_mask, need_weights)
        return (logits, {"encoder": encoder_weights, "decoder": decoder_weights}) if need_weights else logits

    @torch.no_grad()
    def greedy_decode(self, src_ids, src_padding_mask=None, max_steps=32, bos_id=1, eos_id=20):
        """从 BOS 开始，每步取最后一个位置的最大分数并追加动作 ID。遇 EOS 或步数预算即结束；Encoder 只运行一次。"""
        was_training = self.training
        self.eval()
        try:
            memory, _ = self.encode(src_ids, src_padding_mask)
            ids = torch.full((src_ids.size(0), 1), bos_id, dtype=torch.long, device=src_ids.device)
            finished = torch.zeros(src_ids.size(0), dtype=torch.bool, device=src_ids.device)
            for _ in range(max_steps):
                logits, _ = self.decode(ids, memory, src_padding_mask)
                scores = logits[:, -1].clone()
                scores[:, [0, bos_id]] = -torch.inf  # Only PAD/BOS; no feasibility rules.
                next_ids = scores.argmax(-1).masked_fill(finished, eos_id)
                ids = torch.cat([ids, next_ids[:, None]], dim=1)
                finished |= next_ids.eq(eos_id)
                if finished.all():
                    break
            return ids[:, 1:]
        finally:
            self.train(was_training)
