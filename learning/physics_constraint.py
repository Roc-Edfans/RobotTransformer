"""M7 与同口径 Greedy 的静态 memory 解码。M7 用现有执行器试探联合动作的物理可行性。"""
from copy import deepcopy
from dataclasses import dataclass, field

import torch

from dataset.state_codec import restore_state
from environment import Action, execute
from .data import source_padding_mask
from .tokenizer import ACTION_TO_ID, ACTION_TOKENS, ids_to_actions


ACTIONS = {i: Action(**ids_to_actions([i])[0]) for i in range(2, len(ACTION_TOKENS))}


def check_physics(env, candidates):
    """在互相独立的当前环境副本上试执行每个动作，返回执行器的成功标记、原因和路径。"""
    return {idx: execute(deepcopy(env), ACTIONS[idx]) for idx in candidates}


@dataclass
class DecodingResult:
    """保存尝试过的动作、屏蔽最高分动作的事件、候选计数以及终止原因。"""
    actions: list[dict] = field(default_factory=list)
    mask_events: list[dict] = field(default_factory=list)
    checked_candidates: int = 0
    rejected_candidates: int = 0
    termination: str = 'STEP_LIMIT'
    execution_reason: str | None = None


@torch.inference_mode()
def rollout(model, tokenizer, instruction, initial_state, max_steps=32, *, constrained):
    """只读取指令、初始观测、自身动作前缀和当前仿真状态。每步选最高分合法动作，执行后更新环境。"""
    env = restore_state(initial_state)
    rows = tokenizer.encode({'instruction': instruction, 'initial_state': initial_state})
    entity_rows = getattr(tokenizer, 'uses_entity_rows', True)
    source = torch.tensor([rows], dtype=torch.float32 if entity_rows else torch.long)
    padding = source_padding_mask(source)
    memory, _ = model.encode(source, padding)
    history = [ACTION_TO_ID['BOS']]
    result = DecodingResult()

    for step in range(1, max_steps + 1):
        prefix = torch.tensor([history], dtype=torch.long)
        logits, _ = model.decode(prefix, memory) if entity_rows else model.decode(prefix, memory, padding)
        scores = logits[0, -1].clone()
        scores[:2] = -torch.inf  # PAD and BOS are reserved in both modes.
        scores.masked_fill_(~scores.isfinite(), -torch.inf)
        finite = scores.isfinite().nonzero().flatten().tolist()
        if not finite:
            result.termination = 'NO_AVAILABLE_ACTION'
            result.execution_reason = 'NO_FINITE_MODEL_CANDIDATE'
            break
        original = scores.argmax().item()
        selected = original
        checks = None
        if constrained:
            checks = check_physics(env, finite)
            rejected = [idx for idx, outcome in checks.items() if not outcome.success]
            result.checked_candidates += len(checks)
            result.rejected_candidates += len(rejected)
            if rejected:
                scores[rejected] = -torch.inf
            selected = scores.argmax().item() if len(rejected) < len(finite) else None
            if original != selected:
                result.mask_events.append({'step': step, 'rejected': ACTION_TOKENS[original],
                                           'replacement': ACTION_TOKENS[selected] if selected is not None else None,
                                           'reason': checks[original].reason})
            if selected is None:
                result.termination = 'NO_AVAILABLE_ACTION'
                result.execution_reason = 'NO_PHYSICALLY_LEGAL_CANDIDATE'
                break

        action = ACTIONS[selected]
        execution = execute(env, action)
        if checks is not None and execution != checks[selected]:
            raise RuntimeError('Physics check and live execution disagree')
        result.actions.append({'name': action.name, 'entity_id': action.entity_id})
        if not execution.success:
            result.termination = 'PHYSICAL_FAILURE'
            result.execution_reason = execution.reason
            break
        if env.terminated:
            result.termination = 'EOS'
            break
        history.append(selected)
    return result
