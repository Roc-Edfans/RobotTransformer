"""Create strictly nested V3 training sets, with a full V3 replay audit."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .analyze_dataset import all_selectors, audit
from .generate_dataset import generate
from .split_manager import load_config
from .state_codec import digest
from .task import Task


def read_rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def physical_key(state):
    """Canonical initial observations under renaming of object/container IDs."""
    box_positions = {box['id']: box['position'] for box in state['containers']}
    return digest([state['width'], state['height'], state['robot'], sorted(state['obstacles']),
                   sorted((tuple(box['position']), box['color'], box['capacity']) for box in state['containers']),
                   sorted((tuple(obj['position']), obj['color'], obj['shape'],
                           tuple(box_positions.get(obj['container_id'], ()))) for obj in state['objects'])])


def verify_physical_groups(samples):
    groups, by_group = {}, Counter()
    for row in samples:
        group = row['scene_group_id']
        key = physical_key(row['initial_state'])
        if groups.setdefault(key, group) != group:
            raise ValueError(f'Physical scene reused by distinct groups: {group}')
        by_group[group] += 1
    if set(by_group.values()) != {2}:
        raise ValueError('A V3 scene group does not contain exactly two rows')
    return len(groups)


def distributions(samples):
    operations, lengths, selectors, layouts, occupied, templates, pairs = (Counter() for _ in range(7))
    total_boxes = occupied_boxes = 0
    for row in samples:
        task = Task.from_dict(row['task'])
        operations.update(sub.operation for sub in task.subtasks)
        lengths[row['num_subtasks']] += 1
        selectors.update(selector.mode for selector in all_selectors(task))
        layouts[row['environment_metadata']['layout']] += 1
        templates.update(row['template_family_ids'])
        boxes = row['initial_state']['containers']
        count = sum(box['occupied'] for box in boxes)
        occupied[count] += 1
        occupied_boxes += count
        total_boxes += len(boxes)
        if row['pair_id']:
            pairs[row['counterfactual_type']] += 1
    return {'samples': len(samples), 'operations': dict(operations), 'task_lengths': dict(lengths),
            'selector_modes': dict(selectors), 'layouts': dict(layouts), 'occupied_boxes_per_scene': dict(occupied),
            'template_families': dict(templates), 'occupied_boxes': occupied_boxes, 'total_boxes': total_boxes,
            'initial_box_occupancy': occupied_boxes / total_boxes,
            'counterfactual_pairs': {kind: n // 2 for kind, n in pairs.items()}}


def compare(reference, current, spec):
    distance = {}
    for name in ('operations', 'task_lengths', 'selector_modes', 'layouts', 'occupied_boxes_per_scene', 'template_families'):
        left, right = reference[name], current[name]
        ltotal, rtotal = sum(left.values()), sum(right.values())
        distance[name] = 0.5 * sum(abs(left.get(k, 0)/ltotal - right.get(k, 0)/rtotal) for k in left.keys() | right.keys())
    occupancy = abs(current['initial_box_occupancy'] - reference['initial_box_occupancy'])
    if max(distance.values()) > spec['max_distribution_total_variation'] or occupancy > spec['max_box_occupancy_delta']:
        raise ValueError(f'Distribution deviates from V3 training: TV={distance}, occupancy={occupancy:.5f}')
    return {'total_variation': distance, 'box_occupancy_absolute_delta': occupancy}


def expand(spec):
    data, output = Path(spec['data_dir']), Path(spec['expanded_dir'])
    if output.resolve() == data.resolve():
        raise ValueError('Expansion destination must differ from the frozen V3 directory')
    frozen_manifest = (data / 'manifest.json').read_bytes()
    frozen = json.loads(frozen_manifest)
    config = load_config(spec['dataset_config'])
    if config != frozen['config']:
        raise ValueError('V3 generation configuration differs from the frozen data manifest')
    originals = {name: (data / f'{name}.jsonl').read_bytes() for name in frozen['file_hashes']}
    if {name: sha(raw) for name, raw in originals.items()} != frozen['file_hashes']:
        raise ValueError('Frozen data hash mismatch')
    original_rows = read_rows(originals['train'])
    existing_manifest = output / 'manifest.json'
    if existing_manifest.is_file():
        existing = json.loads(existing_manifest.read_bytes())
        required = []
        size = len(original_rows)
        for block in spec['blocks']:
            size += block['count']
            required.append(str(size))
        if (existing['frozen_manifest_sha256'] != sha(frozen_manifest) or
                not set(required) <= existing['datasets'].keys() or not existing['audit']['byte_prefix_nesting']):
            raise ValueError('Existing audited expansion does not cover the requested plan')
        parent = originals['train']
        for dataset in sorted(existing['datasets'].values(), key=lambda item: item['samples']):
            contents = (output / dataset['file']).read_bytes()
            if sha(contents) != dataset['sha256'] or sha(parent) != dataset['parent_sha256'] or not contents.startswith(parent):
                raise ValueError(f"Existing expanded training data failed validation: {dataset['file']}")
            parent = contents
        print(f'Reusing audited training files for sizes {", ".join(required)}.', flush=True)
        return
    heldout = [row for name, raw in originals.items() if name != 'train' for row in read_rows(raw)]
    intervals = {name: (entry['seed_start'], entry['seed_start'] + entry['count'] * config['max_attempts_per_sample'])
                 for name, entry in config['splits'].items()}
    original_pairs = config['counterfactual_pairs']
    quotas = Counter(original_pairs)
    full_rows = list(original_rows)
    raw_parts = [originals['train']]
    if not raw_parts[0].endswith(b'\n'):
        raise ValueError('Frozen training file is missing its final line terminator')
    original_profile = distributions(original_rows)
    profiles = {'2000': original_profile}
    manifest = {'version': 'V3-expanded', 'frozen_manifest_sha256': sha(frozen_manifest),
                'frozen_split_hashes': frozen['file_hashes'], 'config': spec, 'blocks': [], 'datasets': {},
                'distributions': profiles, 'distribution_drift_vs_2000': {}}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='generation_', dir=output) as temporary:
        temporary = Path(temporary)
        for index, block in enumerate(spec['blocks']):
            count, seed = block['count'], block['seed_start']
            end = seed + count * config['max_attempts_per_sample']
            if any(seed < right and left < end for left, right in intervals.values()):
                raise ValueError('Expansion seed range overlaps a reserved range')
            intervals[f'block_{index}'] = (seed, end)
            block_quotas = {kind: int(n * block['pair_multiplier']) for kind, n in original_pairs.items()}
            stage_config = dict(config, splits={'train': {'count': count, 'seed_start': seed}},
                                counterfactual_splits=['train'], counterfactual_pairs=block_quotas)
            stage = generate(stage_config, temporary / f'block_{index}', blocked_samples=[*full_rows, *heldout],
                             sample_id_start=len(full_rows), pair_id_start=sum(quotas.values()))
            raw = (temporary / f'block_{index}' / 'train.jsonl').read_bytes()
            rows = read_rows(raw)
            profile = distributions(rows)
            manifest['blocks'].append({'count': count, 'seed_range': [seed, end], 'sha256': sha(raw),
                                       'generation': stage['splits']['train'], 'seconds': stage['generation_seconds'],
                                       'distribution': profile, 'drift_vs_2000': compare(original_profile, profile, spec)})
            full_rows.extend(rows)
            raw_parts.append(raw)
            quotas.update(block_quotas)
            size = len(full_rows)
            profiles[str(size)] = distributions(full_rows)
            manifest['distribution_drift_vs_2000'][str(size)] = compare(original_profile, profiles[str(size)], spec)
            if profiles[str(size)]['counterfactual_pairs'] != quotas:
                raise ValueError('Nested set has incorrect counterfactual quotas')
            joined = b''.join(raw_parts)
            name = f'train_{size}.jsonl'
            (temporary / name).write_bytes(joined)
            manifest['datasets'][str(size)] = {'file': name, 'samples': size, 'sha256': sha(joined),
                                              'parent_sha256': sha(joined[:-len(raw)]), 'counterfactual_pairs': sum(quotas.values())}
        audit_config = deepcopy(config)
        audit_config['splits']['train']['count'] = len(full_rows)
        audited = [*full_rows, *heldout]
        validated = audit(audited, audit_config, seed_ranges={'train': [intervals['train'], *[tuple(b['seed_range']) for b in manifest['blocks']]]},
                          pair_quotas={'train': dict(quotas)})
        unique_physics = verify_physical_groups(audited)
        manifest['audit'] = {key: validated[key] for key in ('replay_total', 'replay_successes', 'verified_pre_action_states',
                             'scene_groups', 'duplicate_samples', 'cross_split_environment_leaks', 'scene_group_leaks', 'future_state_leaks')}
        manifest['audit'].update(new_training_samples=len(full_rows) - len(original_rows),
                                 distinct_physical_observations=unique_physics, physical_cross_group_collisions=0,
                                 byte_prefix_nesting=True, verified_language_roundtrip=len(audited),
                                 new_verified_pre_action_states=sum(len(row['actions']) for row in full_rows[len(original_rows):]))
        for dataset in manifest['datasets'].values():
            (temporary / dataset['file']).replace(output / dataset['file'])
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (temporary / 'manifest.json').replace(output / 'manifest.json')
    print(json.dumps(manifest['audit']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/data_scaling.yaml')
    options = parser.parse_args()
    expand(yaml.safe_load(Path(options.config).read_text(encoding='utf-8')))
