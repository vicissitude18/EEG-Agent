import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from eeg_demo.agent import refine_v2
from eeg_demo.agent.local_qwen import MAX_NEW_TOKENS, parse_tool_output
from eeg_demo.agent.run_v2 import EvidenceAgent, SCHEMAS
from eeg_demo.agent.schema_utils import isolated_schema
from eeg_demo.paths import ROOT, resolve_model_path, save


class EvidenceRegressions(unittest.TestCase):
    def make_agent(self, phase, *, candidates=(), reviews=None):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        agent = EvidenceAgent.__new__(EvidenceAgent)
        agent.case_dir = Path(folder.name)
        agent.phase = phase
        agent.index = 0
        agent.last_error = ''
        agent.question = 'Test one EEG input'
        agent.guarded = False
        agent.engine = SimpleNamespace(
            duration=1200, candidates=list(candidates), reviews=reviews or {},
        )
        agent.trace = []
        agent.decisions = []
        agent.stats = {
            'model_calls': 0, 'invalid_calls': 0, 'tool_dispatches': 0,
            'submission_rejections': 0,
        }
        return agent

    def test_rejects_evidence_from_another_candidate(self):
        agent = self.make_agent(
            'assess_candidate',
            candidates=[{'candidate_id': 'C1'}],
            reviews={'C1': {'evidence_ids': {
                'temporal': 'C1.temporal',
                'spectral': 'C1.spectral',
                'cross_channel': 'C1.cross_channel',
            }}},
        )
        agent.pending = [{
            'name': 'assess_candidate',
            'arguments': {
                'candidate_id': 'C1',
                'temporal_evidence_id': 'C1.temporal',
                'temporal_reason': 'The line length rises from 80 to 120.',
                'spectral_evidence_id': 'C2.spectral',
            },
        }]

        agent.handle_tool_calls('')

        self.assertEqual(agent.stats['submission_rejections'], 1)
        self.assertIn('spectral evidence ID', agent.last_error)
        self.assertEqual(agent.decisions, [])
        self.assertEqual(agent.index, 0)
        self.assertFalse((agent.case_dir / 'decisions.json').exists())

    def test_constraints_stay_in_their_own_fields(self):
        shared = SCHEMAS['assess_candidate']['function']['parameters']['properties']
        local = isolated_schema(SCHEMAS['assess_candidate'])
        properties = local['function']['parameters']['properties']

        properties['candidate_id']['enum'] = ['C1']
        properties['onset_sec']['maximum'] = 30

        self.assertNotIn('enum', properties['temporal_reason'])
        self.assertNotIn('enum', properties['temporal_evidence_id'])
        self.assertNotIn('enum', shared['candidate_id'])
        self.assertNotIn('maximum', properties['offset_sec'])
        self.assertNotIn('maximum', shared['onset_sec'])

    def test_unclosed_call_at_limit_is_counted_in_saved_trace(self):
        agent = self.make_agent('scan_recording')
        raw = '<tool_call>\n{"name":"scan_recording","arguments":{'
        calls, stats = parse_tool_output(
            raw, output_tokens=MAX_NEW_TOKENS, max_new_tokens=MAX_NEW_TOKENS,
        )
        agent.backend = Mock()
        agent.backend.generate.return_value = raw, calls, stats

        response = agent.call_model()
        agent.handle_tool_calls(response)

        self.assertEqual(agent.pending, [])
        trace = json.loads((agent.case_dir / 'trace.json').read_text(encoding='utf-8'))
        self.assertEqual(trace['stats']['invalid_calls'], 1)
        self.assertEqual(trace['stats']['tool_dispatches'], 0)
        self.assertEqual(trace['events'][-1]['kind'], 'tool_call_truncated')
        self.assertIn('truncated', agent.last_error)

    def test_closed_tool_call_at_token_limit_is_parsed(self):
        raw = '<tool_call>{"name":"scan_recording","arguments":{}}</tool_call>'
        calls, stats = parse_tool_output(
            raw, output_tokens=MAX_NEW_TOKENS, max_new_tokens=MAX_NEW_TOKENS,
        )
        self.assertEqual(calls, [{'name': 'scan_recording', 'arguments': {}}])
        self.assertIs(stats['truncated_tool_call'], False)


class ModelPathRegressions(unittest.TestCase):
    def test_argument_precedes_environment_variable(self):
        with patch.dict(os.environ, {'EEG_AGENT_MODEL_PATH': 'environment-snapshot'}):
            self.assertEqual(resolve_model_path('explicit-snapshot'), 'explicit-snapshot')
            self.assertEqual(resolve_model_path(), 'environment-snapshot')

    def test_default_uses_cached_revision_from_model_source(self):
        spec = json.loads((ROOT / 'model_source.json').read_text(encoding='utf-8'))
        with (
            patch.dict(os.environ, {'EEG_AGENT_MODEL_PATH': ''}),
            patch('huggingface_hub.snapshot_download', return_value='cached-snapshot') as download,
        ):
            self.assertEqual(resolve_model_path(), 'cached-snapshot')
        download.assert_called_once_with(
            repo_id=spec['model'], revision=spec['revision'], local_files_only=True,
        )

    def test_missing_local_cache_explains_how_to_configure_model(self):
        with (
            patch.dict(os.environ, {'EEG_AGENT_MODEL_PATH': ''}),
            patch('huggingface_hub.snapshot_download', side_effect=FileNotFoundError),
        ):
            with self.assertRaisesRegex(RuntimeError, 'pass --model-path'):
                resolve_model_path()

    def test_boundary_review_passes_the_cli_path_to_the_backend(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        source, output = root / 'original', root / 'review'
        original = {
            'candidate_id': 'C1',
            'decision': 'uncertain',
            'measurement_support': {'meets_minimum_measurement_support': True},
            'evidence_file': 'C1_evidence.json',
            'proposed_interval': [10, 40],
            'origin': 'screen',
        }
        save(source / 'runs.json', [{
            'case': 1, 'prediction': {'candidates': [original]}, 'elapsed_seconds': 0, 'stats': {},
        }])
        save(source / 'environment.json', {
            'analysis_seconds': 0, 'model_load_seconds': 0, 'peak_torch_memory_bytes': 0,
            'code_sha256': {},
        })
        save(source / 'case_01/C1_evidence.json', {})
        backend = Mock(load_seconds=0)
        backend.torch.cuda.max_memory_allocated.return_value = 0
        reviewer = Mock(stats={})
        reviewer.final_prediction = {'candidates': [{**original, 'onset_sec': 10, 'offset_sec': 40}]}
        argv = [
            'refine_v2', '--source', str(source), '--output', str(output),
            '--model-path', 'explicit-snapshot',
        ]
        with (
            patch.object(sys, 'argv', argv),
            patch.dict(os.environ, {'EEG_AGENT_MODEL_PATH': 'environment-snapshot'}),
            patch.object(refine_v2, 'LocalQwen', return_value=backend) as load,
            patch.object(refine_v2, 'SavedEvidenceAgent', return_value=reviewer),
        ):
            refine_v2.main()

        load.assert_called_once_with('explicit-snapshot')
        reviewer.run.assert_called_once()
        self.assertTrue((output / 'case_01/prediction.json').is_file())
        self.assertFalse((source / 'case_01/prediction.json').exists())
