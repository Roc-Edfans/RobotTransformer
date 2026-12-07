"""历史报告的统一位置与经核验的归档路径。"""
import hashlib
import json
from pathlib import Path
import re


REPORTS = Path('docs/reports')
LAYOUT = Path('docs/audit/layout_changes.json')
REPORT_NAMES = frozenset({
    'technical_report.md', 'baseline_report.md', 'baseline_diagnosis.md',
    'entity_encoding_report.md', 'pointer_report.md', 'm4b_verification_report.md',
    'pointer_ablation_report.md', 'dual_branch_report.md', 'data_scaling_report.md',
    'dynamic_feedback_report.md', 'm6_diagnosis.md', 'physics_constraint_report.md',
})
ROOT_LINK = re.compile(r'(\]\()((?:outputs/|data/|configs/|checkpoints/|learning/|models/|'
                       r'dataset/|environment/|tests/)[^\s)]+|(?:README\.md|train\.py|'
                       r'evaluate\.py)(?=[)#]))')


def rebase_report_links(document):
    """将旧报告的仓库根目录链接改为相对报告目录的链接。"""
    return ROOT_LINK.sub(r'\1../../\2', document)


def write_report(name, document):
    """更新统一目录中的正式报告，使用临时文件保证写入完整。"""
    if name not in REPORT_NAMES:
        raise ValueError(f'Unknown technical report: {name}')
    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / name
    pending = target.with_suffix('.tmp')
    pending.write_text(rebase_report_links(document), encoding='utf-8')
    pending.replace(target)


def file_sha256(path):
    """读取文件的 SHA256。"""
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def historical_match(path, expected):
    """检查原文件或整理清单中记录的对应文件及其摘要。"""
    path = Path(path)
    if path.is_file() and file_sha256(path) == expected:
        return True
    if not LAYOUT.is_file():
        return False
    entry = json.loads(LAYOUT.read_bytes())['hash_redirects'].get(path.as_posix())
    if not entry or expected not in entry['previous_hashes']:
        return False
    retained = Path(entry['retained_path'])
    return retained.is_file() and file_sha256(retained) == entry['retained_sha256']
