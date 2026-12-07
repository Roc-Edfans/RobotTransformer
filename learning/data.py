"""加载冻结数据与词表，组装训练 batch，并计算标准分类或 Pointer 的 token 损失。"""
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from .tokenizer import ACTION_TOKENS, Tokenizer, action_ids


def load_splits(data_dir="data", splits=None, train_file=None):
    """按 manifest 读取指定 JSONL 并校验 SHA256 和样本数。扩充数据只替换训练文件。"""
    root = Path(data_dir)
    original_manifest = (root / "manifest.json").read_bytes()
    manifest = json.loads(original_manifest)
    result = {}
    for split in splits or manifest["file_hashes"]:
        path = root / f"{split}.jsonl"
        expected_hash = manifest["file_hashes"][split]
        expected_count = manifest["splits"][split]["accepted"]
        if split == 'train' and train_file is not None:
            path = Path(train_file)
            expansion = json.loads((path.parent / 'manifest.json').read_bytes())
            if (expansion['frozen_manifest_sha256'] != hashlib.sha256(original_manifest).hexdigest()
                    or expansion['frozen_split_hashes'] != manifest['file_hashes']):
                raise ValueError('Expansion references a different frozen V3 dataset')
            matches = [entry for entry in expansion['datasets'].values() if entry['file'] == path.name]
            if len(matches) != 1:
                raise ValueError(f'Training file is absent from the expansion manifest: {path}')
            expected_hash, expected_count = matches[0]['sha256'], matches[0]['samples']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f"Frozen data hash mismatch: {split}")
        samples = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        if len(samples) != expected_count:
            raise ValueError(f"Frozen data count mismatch: {split}")
        result[split] = samples
    return result


def experiment_tokenizer(samples, config):
    """从训练指令组词表。扩充规模对照可沿用已登记的词 ID 顺序。"""
    discovered = Tokenizer.build(samples)
    architecture = config.get('architecture', 'm2')
    discovered.architecture = architecture
    if 'vocabulary_reference' not in config:
        return discovered, None
    reference = json.loads(Path(config['vocabulary_reference']).read_bytes())
    if reference['action_tokens'] != ACTION_TOKENS:
        raise ValueError('Historical action vocabulary differs from the current action vocabulary')
    tokenizer = Tokenizer(reference['tokens'], architecture)
    if tokenizer.token_to_id != reference['token_to_id']:
        raise ValueError('Historical token ID mapping does not match the historical vocabulary')
    new_tokens = sorted(set(discovered.tokens) - set(tokenizer.tokens))
    return tokenizer, {'input_tokens': len(tokenizer.tokens), 'action_tokens': len(ACTION_TOKENS),
                       'reference': config['vocabulary_reference'], 'exact_discovered_match': discovered.tokens == tokenizer.tokens,
                       'expanded_training_words_mapped_to_unk': new_tokens,
                       'ordered_vocabulary_sha256': hashlib.sha256(json.dumps(tokenizer.tokens).encode()).hexdigest()}


class ActionDataset(Dataset):
    """把观测编码和专家动作编号分开，保存可被 DataLoader 批量读取的张量。"""
    def __init__(self, samples, tokenizer):
        self.samples = samples
        self.encoded = [(torch.tensor(tokenizer.encode(s), dtype=torch.float32 if tokenizer.uses_entity_rows else torch.long),
                         torch.tensor(action_ids(s["actions"]), dtype=torch.long)) for s in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.encoded[index]


def collate_fn(batch):
    """右侧补零。目标是 [a0,…,EOS]，Decoder 输入为 [BOS,a0,…]，两者在同一对应位置对齐。"""
    src, targets = zip(*batch)
    decoder = [torch.cat([torch.tensor([1]), target[:-1]]) for target in targets]
    src_ids = pad_sequence(src, batch_first=True, padding_value=0)
    decoder_ids = pad_sequence(decoder, batch_first=True, padding_value=0)
    target_ids = pad_sequence(targets, batch_first=True, padding_value=0)
    return {"src_ids": src_ids, "src_padding_mask": source_padding_mask(src_ids),
            "decoder_input_ids": decoder_ids, "target_ids": target_ids,
            "target_padding_mask": decoder_ids.eq(0)}


def make_loader(samples, tokenizer, batch_size, shuffle=False, seed=42):
    return DataLoader(ActionDataset(samples, tokenizer), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate_fn, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def batch_logits(model, batch):
    """以相同关键张量调用当前模型。返回未归一化分类分数或 Pointer 联合对数概率。"""
    return model(batch["src_ids"], batch["decoder_input_ids"],
                 batch["src_padding_mask"], batch["target_padding_mask"])


def source_padding_mask(src):
    """词序列的零编号或实体序列的全零行生成 [B, S] 掩码。"""
    return src.eq(0).all(-1) if src.ndim == 3 else src.eq(0)


def token_loss(logits, targets, log_probs=False):
    """对 [B, T, V] 中非 PAD 目标求损失之和。标准模型用交叉熵，Pointer 联合对数概率用 NLL。"""
    loss = torch.nn.functional.nll_loss if log_probs else torch.nn.functional.cross_entropy
    return loss(logits.reshape(-1, logits.size(-1)),
                                             targets.reshape(-1), ignore_index=0, reduction="sum")
