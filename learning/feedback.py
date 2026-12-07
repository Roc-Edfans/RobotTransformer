"""M6 的历史动作位置采样、双状态对齐和仿真闭环。"""
from collections import Counter
import random

import torch
from torch.utils.data import DataLoader, Dataset

from dataset.state_codec import observation, restore_state, state_before_action
from environment import Action, execute
from models.entity_encoder import encode_entities
from .data import collate_fn, source_padding_mask
from .tokenizer import ACTION_TOKENS, ACTION_TO_ID, action_ids, ids_to_actions


def entity_key(row):
    kind = int(row[1])
    return (kind, row[8], row[9]) if kind == 5 else (kind, int(row[2]))


def paired_source(initial_rows, current, vocabulary):
    """按稳定实体键对齐 S0 与 St，拼接两份 23 列行。"""
    rows = encode_entities(current, vocabulary)
    current_by_key = {entity_key(row): row for row in rows}
    initial_keys = {entity_key(row) for row in initial_rows if row[1]}
    if len(current_by_key) != len(rows) or initial_keys != current_by_key.keys():
        raise ValueError('Initial and current observations have different entity identities')
    return torch.tensor([row + (current_by_key[entity_key(row)] if row[1] else row) for row in initial_rows],
                        dtype=torch.float32)


class FeedbackDataset(Dataset):
    """每轮为每条训练轨迹选一个位置，或为全位置评价枚举全部专家位置。"""
    def __init__(self, samples, tokenizer, all_positions, seed, *, feedback=True):
        self.samples = samples
        self.vocabulary = tokenizer.token_to_id
        self.initial_rows = [tokenizer.encode(row) for row in samples]
        self.actions = [action_ids(row['actions']) for row in samples]
        self.seed = seed
        self.feedback = feedback
        self.positions = ([(i, t) for i, actions in enumerate(self.actions) for t in range(len(actions))]
                          if all_positions else [])
        if not all_positions:
            self.select_epoch(1)

    def select_epoch(self, epoch):
        """按种子、轨迹和循环生成位置排列。同一个循环内各位置无放回出现。"""
        self.positions = []
        for index, actions in enumerate(self.actions):
            cycle, offset = divmod(epoch - 1, len(actions))
            order = list(range(len(actions)))
            random.Random(f'{self.seed}:{index}:{cycle}').shuffle(order)
            self.positions.append((index, order[offset]))
        counts = Counter(ACTION_TOKENS[self.actions[i][t]].split('_')[0] for i, t in self.positions)
        return {'by_action': dict(counts), 'positions_seen': sum(min(epoch, len(a)) for a in self.actions),
                'positions_total': sum(len(a) for a in self.actions), 'trajectories': len(self.samples)}

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        sample_index, t = self.positions[index]
        sample = self.samples[sample_index]
        current = state_before_action(sample, t) if self.feedback else sample['initial_state']
        source = paired_source(self.initial_rows[sample_index], current, self.vocabulary)
        return source, torch.tensor(self.actions[sample_index][:t + 1], dtype=torch.long)


def feedback_collate(batch):
    """使用当前动作前状态和历史前缀，损失只监督当前时刻的下一动作。"""
    result = collate_fn(batch)
    # Each row sees S_t and BOS,a_0,...,a_(t-1); only a_t is supervised.
    positions = result['target_ids'].ne(0).sum(dim=-1) - 1
    supervised = torch.arange(result['target_ids'].size(1))[None, :].eq(positions[:, None])
    result['target_ids'] = result['target_ids'].masked_fill(~supervised, 0)
    return result


def feedback_loader(samples, tokenizer, batch_size, *, training, seed, feedback=True):
    dataset = FeedbackDataset(samples, tokenizer, all_positions=not training, seed=seed, feedback=feedback)
    return DataLoader(dataset, batch_size=batch_size, shuffle=training, num_workers=0,
                      collate_fn=feedback_collate, generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def rollout(model, tokenizer, instruction, initial_state, max_steps=32, *, feedback=True, trace=None):
    # The caller supplies only observable fields. Task semantics are scored after rollout.
    """执行模型自身的预测并读取执行后的观测。固定初态消融在全程使用同一 memory。"""
    env = restore_state(initial_state)
    initial = observation(env)
    rows = tokenizer.encode({'instruction': instruction, 'initial_state': initial})
    history, actions = [ACTION_TO_ID['BOS']], []
    memory = None
    for _ in range(max_steps):
        if feedback or memory is None:
            current = observation(env) if feedback else initial
            source = paired_source(rows, current, tokenizer.token_to_id)[None, ...]
            memory, _ = model.encode(source, source_padding_mask(source))
        scores, _ = model.decode(torch.tensor([history]), memory)
        next_id = scores[0, -1].argmax().item()
        raw = ids_to_actions([next_id])[0]
        result = execute(env, Action(**raw))
        actions.append(raw)
        if trace is not None:
            trace.append({'action': raw, 'success': result.success, 'reason': result.reason,
                          'path': result.path, 'state': observation(env)})
        if not result.success or env.terminated:
            break
        history.append(next_id)
    return actions
