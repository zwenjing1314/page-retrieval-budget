"""Source-bound paper extracts and a CPU-only upstream pooler gradient probe.

No model loading, training, GPU use or external network access.
"""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'training/upstream/colpali'


class Extract(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.blocks = {}
        self.math = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        identifier = attrs.get('id')
        if tag not in {'br', 'img', 'meta', 'link', 'hr', 'input', 'source', 'wbr'}:
            self.stack.append((tag, identifier))
        if identifier:
            self.blocks[identifier] = []
        if tag == 'math':
            self.handle_data(attrs.get('alttext', ''))
            self.math += 1

    def handle_endtag(self, tag):
        if tag == 'math':
            self.math = max(0, self.math - 1)
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if not self.math and data.strip():
            for _, identifier in self.stack:
                if identifier:
                    self.blocks[identifier].append(data.strip())


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    paper = ROOT / 'training/sources/audit-20261116T055355Z/light-paper-v1.html'
    parser = Extract()
    parser.feed(paper.read_text(encoding='utf-8'))
    anchors = ['S3', 'S5.SS1', 'S5.SS2', 'S5.SS3.p1', 'S5.SS3.p2',
               'S5.T2', 'S6.p2', 'S6.p3', 'S6.p4', 'S6.T3', 'A2.SS1', 'A2.SS2']
    evidence = {identifier: {'url': 'https://arxiv.org/html/2506.04997v1#' + identifier,
                             'text': ' '.join(parser.blocks[identifier])} for identifier in anchors}
    (output / 'paper-excerpts.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    paths = ['scripts/configs/pali/train_colpali_pt_model.yaml', 'scripts/configs/tr_args/default_tr_args.yaml',
             'colpali_engine/trainer/colmodel_training.py', 'colpali_engine/trainer/contrastive_trainer.py',
             'colpali_engine/compression/token_pooling/hierarchical_token_pooling.py',
             'colpali_engine/models/paligemma/colpali/processing_colpali.py',
             'colpali_engine/loss/late_interaction_losses.py', 'pyproject.toml']
    source_hashes = {path: hashlib.sha256((UPSTREAM / path).read_bytes()).hexdigest() for path in paths}
    revision = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    search = subprocess.run(['git', '-C', str(UPSTREAM), 'grep', '-n', '-i', '-E',
                             'light.colpali|light.colqwen|2506.04997', revision, '--',
                             'scripts', 'colpali_engine', 'README.md'], capture_output=True, text=True)
    if search.returncode not in (0, 1):
        raise RuntimeError(search.stderr)
    sys.path.insert(0, str(UPSTREAM))
    import torch
    from colpali_engine.compression.token_pooling.hierarchical_token_pooling import HierarchicalTokenPooler
    torch.manual_seed(20261116)
    x = torch.nn.functional.normalize(torch.randn(16, 8), dim=-1).requires_grad_()
    pooler = HierarchicalTokenPooler()
    try:
        pooler.pool_embeddings([x], pool_factor=4)
    except RuntimeError as exc:
        grad_error = str(exc)
        if 'numpy' not in grad_error.lower():
            raise
    else:
        raise AssertionError('Unexpected result: revise the source analysis')
    with warnings.catch_warnings(record=True) as caught:
        y = pooler.pool_embeddings([x.detach()], pool_factor=4)[0]
    assert not y.requires_grad
    report = dict(kind='paper_and_upstream_audit_not_training', upstream_commit=revision,
        paper_sha256=hashlib.sha256(paper.read_bytes()).hexdigest(), source_sha256=source_hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixed_commit_keyword_search=dict(paths=['scripts', 'colpali_engine', 'README.md'],
            exit_code=search.returncode, matches=search.stdout, limitation='No keyword matches do not prove absence of unnamed/private implementations'),
        cpu_pooler_probe=dict(input_shape=list(x.shape), pool_factor=4,
            requires_grad_input_error=grad_error, detached_output_shape=list(y.shape),
            detached_output_requires_grad=y.requires_grad, warnings=[str(w.message) for w in caught]),
        conclusions=['Existing upstream pooler is not a drop-in compression-aware training module',
                     'This does not identify the Light-ColPali authors experiment implementation'])
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args().output)
