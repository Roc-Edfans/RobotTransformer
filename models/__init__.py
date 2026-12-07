"""根据配置中的 architecture 选择现有模型类。M7 是独立解码方式，由 M5-B 提供分数。"""
from .transformer import Transformer


def build_model(tokenizer, config):
    """按已加载词表大小和保存的结构参数构造模型，权重由调用方严格加载。"""
    if config.get('architecture') == 'm6':
        from .dynamic_feedback import DynamicFeedbackTransformer
        return DynamicFeedbackTransformer(len(tokenizer.tokens), **config['model'])
    if config.get('architecture') == 'm5':
        from .dual_branch import DualBranchTransformer
        return DualBranchTransformer(len(tokenizer.tokens), **config['model'])
    if config.get('architecture') == 'm4a':
        from .pointer import SequencePointerTransformer
        return SequencePointerTransformer(len(tokenizer.tokens), **config['model'])
    if config.get('architecture') == 'm4':
        from .pointer import PointerTransformer
        return PointerTransformer(len(tokenizer.tokens), **config['model'])
    if config.get('architecture', 'm2') == 'm3':
        from .entity_encoder import EntityTransformer
        return EntityTransformer(len(tokenizer.tokens), **config['model'])
    return Transformer(len(tokenizer.tokens), **config['model'])
