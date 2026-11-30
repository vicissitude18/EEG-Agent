import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]


def resolve_model_path(argument=None):
    configured_path = argument or os.environ.get('EEG_AGENT_MODEL_PATH')
    if configured_path:
        return os.path.expanduser(configured_path)

    config = ROOT / 'model_source.json'
    try:
        spec = json.loads(config.read_text(encoding='utf-8'))
        model, revision = spec['model'], spec['revision']
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f'Cannot read the model settings from {config}: {error}') from error

    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo_id=model, revision=revision, local_files_only=True)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f'Local snapshot for {model} at {revision} is unavailable. '
            'Download the snapshot as shown in README.md, pass --model-path, '
            'or set EEG_AGENT_MODEL_PATH.'
        ) from error


def dependencies():
    candidates=[Path(os.environ['EEG_T5_VENDOR'])] if os.environ.get('EEG_T5_VENDOR') else [ROOT/'vendor',ROOT.parent/'eegagent-bench-mvp/vendor']
    for path in candidates:
        if (path/'EEGAgent/main.py').exists() and (path/'EEGAgentBenchmark/eeg_agent_bench').exists():
            os.environ['EEGAGENT_BENCH_MODE']='1'
            sys.path[:0]=[str(path/'EEGAgent'),str(path/'EEGAgentBenchmark')]
            return path
    raise RuntimeError('Run python -m eeg_demo.preparation.bootstrap from the repository root first')
def read_jsonl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
