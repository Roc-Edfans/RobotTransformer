"""M3 起使用的实体输入编码。保留语言词嵌入，并把每个物理实体表示为一行。"""
import math
import torch
from torch import nn
from .transformer import Transformer


def entity_index(entity_id):
    """将物体或容器 ID 映射为共享嵌入编号，0 表示无实体。"""
    if entity_id is None:
        return 0
    kind, index = entity_id.rsplit('_', 1)
    return int(index) + (1 if kind == 'object' else 7)


def encode_entities(state, vocabulary):
    # Row: word,type,id,color,shape,owner,holding,interaction; 15 numeric fields.
    # Numeric: x,y,home_x,home_y,width,height,grasped,capacity,occupied,members[6].
    """把地图、机器人、物体、容器和障碍转为固定顺序的 23 列实体行。"""
    width, height = state['width'], state['height']
    def row(kind, entity=None, position=None):
        v = [0.] * 23
        v[1], v[2] = kind, entity_index(entity)
        if position is not None:
            v[8:10] = [position[0]/max(width-1, 1), position[1]/max(height-1, 1)]
        return v
    result = [row(1)]
    result[0][12:14] = [width, height]
    robot = state['robot']
    v = row(2, position=robot['position'])
    v[6:8] = [entity_index(robot['holding']), entity_index(state['interaction_target'])]
    v[10:12] = [robot['initial_position'][0]/max(width-1, 1), robot['initial_position'][1]/max(height-1, 1)]
    result.append(v)
    for obj in sorted(state['objects'], key=lambda e: e['id']):
        v = row(3, obj['id'], obj['position'])
        v[3:6] = [vocabulary[obj['color']], vocabulary[obj['shape']], entity_index(obj['container_id'])]
        v[14] = float(obj['is_grasped'])
        result.append(v)
    for box in sorted(state['containers'], key=lambda e: e['id']):
        v = row(4, box['id'], box['position'])
        v[3] = vocabulary[box['color']]
        v[15:17] = [box['capacity'], float(bool(box['object_ids']))]
        for member in box['object_ids']:
            v[17 + entity_index(member)-1] = 1
        result.append(v)
    result += [row(5, position=p) for p in sorted(state['obstacles'])]
    return result


class EntityTransformer(Transformer):
    """将实体字段投影到 D 维，语言行仍走词嵌入。输出与原 Transformer 的层接口一致。"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.entity_type = nn.Embedding(6, 8, padding_idx=0)
        self.entity_id = nn.Embedding(11, 16, padding_idx=0)
        self.entity_projection = nn.Linear(8 + 4*16 + 2*self.d_model + 15, self.d_model)

    def source_features(self, src_ids):
        """接收 [B, S, 23]。实体行拼接 7 列类别嵌入与 15 列数值，语言行使用词嵌入。返回 [B, S, D]。"""
        cats = src_ids[..., :8].long()
        features = torch.cat([self.entity_type(cats[..., 1]),
                              *[self.entity_id(cats[..., i]) for i in (2, 5, 6, 7)],
                              self.src_embedding(cats[..., 3]), self.src_embedding(cats[..., 4]),
                              src_ids[..., 8:]], dim=-1)
        entities = self.entity_projection(features)
        language = self.src_embedding(cats[..., 0])
        return torch.where(cats[..., 1:2].ne(0), entities, language)

    def embed_source(self, src_ids):
        return self.position(self.source_features(src_ids) * math.sqrt(self.d_model))

    def encode(self, src_ids, src_padding_mask=None, need_weights=False):
        x = self.embed_source(src_ids)
        weights = [] if need_weights else None
        for layer in self.encoder:
            x, w = layer(x, src_padding_mask, need_weights)
            if need_weights:
                weights.append(w)
        return x, weights
