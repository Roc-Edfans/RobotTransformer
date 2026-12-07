"""M6 历史实验。在 M5-B 的输入投影与位置编码之间注入真实状态差分。"""
import math

from torch import nn

from .dual_branch import DualBranchTransformer


class DynamicFeedbackTransformer(DualBranchTransformer):
    """对同一实体的两份表示应用 E0 + W(Et−E0) + b。新增线性层从零初始化。"""
    uses_state_feedback = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_delta = nn.Linear(self.d_model, self.d_model)
        nn.init.zeros_(self.state_delta.weight)
        nn.init.zeros_(self.state_delta.bias)

    def embed_source(self, src_ids):
        """接收配对的 [B, S, 46]，拆成两份 23 列实体行。语言行绕过残差，之后统一缩放并加位置编码。"""
        initial, current = src_ids.split(23, dim=-1)
        base = self.source_features(initial)
        change = self.source_features(current) - base
        residual = self.state_delta(change).masked_fill(initial[..., 1:2].eq(0), 0)
        return self.position((base + residual) * math.sqrt(self.d_model))
