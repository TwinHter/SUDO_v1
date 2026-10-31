"""V7 inherits V3 appended examples; V7.1 retains V3.1 fixed-pair semantics."""
import ast
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from distillation.tests.test_student_v31 import load_namespace, synthetic_rows, CharTokenizer
from distillation.tests.test_student_v7_1 import real_tokenizer, GenerationTokenizer

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'experiments/training/SUDO_Student_EvidenceFirst_V7.ipynb'
FIXED = ROOT/'experiments/training/SUDO_Student_EvidenceFirst_V7_1.ipynb'
PARENT = ROOT/'experiments/training/SUDO_Student_LabelFirst_V3.ipynb'
TEACHER = ROOT/'results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl'


def load():
    ns = load_namespace(NOTEBOOK)
    source = ''.join(json.loads(NOTEBOOK.read_text())['cells'][10]['source'])
    nodes = [n for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.Assign))]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'v7-metrics', 'exec'), ns)
    ns['configure_student_metrics']()
    ns.update(GENERATED_OUTPUTS={}, EVAL_BATCH_SIZE=2, MAX_GENERATION_TOKENS=384,
              TRAINING_CONTEXT={}, EXAMPLE_DIAGNOSTICS=('main_label_ce', 'aux_ce', 'aux_contribution', 'objective'))
    return ns


class V7Tests(unittest.TestCase):
    def test_update_reports_reads_actual_preflight_token_weights(self):
        ns = load()
        _, supervision = synthetic_rows(ns)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            teacher = root/'teacher.jsonl'
            teacher.write_text('{}\n')
            ns['TEACHER_FULL_PATH'] = str(teacher)
            with contextlib.redirect_stdout(io.StringIO()):
                examples, context, _ = ns['build_evidence_first_examples'](supervision)
            encoded = [ns['tokenized_example'](CharTokenizer(), *example) for example in examples]
            preflight = ns['preflight_training_audit'](encoded, context)
            self.assertNotIn('loss_weight', preflight)
            (root/'training_audit.json').write_text(json.dumps({
                'run_id': 'report-regression', 'preflight': preflight, 'epochs': []}))
            # Execute the actual nested reporter without launching a training subprocess.
            source = ''.join(json.loads(NOTEBOOK.read_text())['cells'][16]['source'])
            training = next(n for n in ast.parse(source).body
                            if isinstance(n, ast.FunctionDef) and n.name == 'run_training')
            reporter = next(n for n in training.body
                            if isinstance(n, ast.FunctionDef) and n.name == 'update_reports')
            factory = ast.parse('def make_reporter():\n    seen_preflight = False\n    return update_reports\n')
            factory.body[0].body.insert(1, reporter)
            ns.update(folder=root, OUTPUT_DIR=str(root), run_id='report-regression',
                      seen_epochs=set(), seen_checkpoints=set(), seen_audit_epochs=set(),
                      notebook_reporting=lambda: False)
            exec(compile(ast.fix_missing_locations(factory), 'actual-update-reports', 'exec'), ns)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                update_reports = ns['make_reporter']()
                update_reports()
                update_reports()
            log = output.getvalue()
            self.assertEqual(log.count('TRAIN AUDIT PREFLIGHT:'), 1)
            self.assertIn("'label_token_weight': 8.0", log)
            self.assertIn("'aux_token_weight': 1.0", log)

    def test_parent_lineage_distinct_knobs_and_same_inference(self):
        import nbformat
        ns = load()
        self.assertEqual(ns['STUDENT_VERSION'], '7')
        self.assertEqual(ns['LABEL_ONLY_FRACTION'], .7)
        self.assertEqual((ns['LABEL_TOKEN_WEIGHT'], ns['AUX_TOKEN_WEIGHT']), (8., 1.))
        self.assertEqual(ns['TEACHER_PRIORITY_POLICY'], 'high_then_low_v1')
        self.assertEqual(ns['run_metadata']()['parent_implementation'], 'label_first_v3')
        nb = json.loads(NOTEBOOK.read_text()); fixed = json.loads(FIXED.read_text())
        parent = json.loads(PARENT.read_text())
        self.assertEqual(nb['cells'][8]['source'], parent['cells'][8]['source'])
        self.assertEqual(nb['cells'][10]['source'], parent['cells'][10]['source'])
        self.assertEqual(nb['cells'][4]['source'], fixed['cells'][4]['source'])
        settings = ''.join(nb['cells'][2]['source'])
        for obsolete in ['EVIDENCE_PAIRS', 'EVIDENCE_BALANCE', 'EVIDENCE_LOSS_WEIGHT']:
            self.assertNotIn(obsolete, settings)
        for n in (nb, fixed):
            nbformat.validate(nbformat.from_dict(n))
            roles = {}; entry = None
            for cell in n['cells']:
                if cell['cell_type'] != 'code': continue
                code = ''.join(cell['source']); tree = ast.parse(code); compile(code, 'cell', 'exec')
                self.assertEqual(cell['outputs'], [])
                if isinstance(tree.body[-1], ast.Expr) and isinstance(tree.body[-1].value, ast.Call):
                    call = tree.body[-1].value
                    if getattr(call.func, 'id', '') == 'remember_worker_cell':
                        roles[ast.literal_eval(call.args[0])] = '\n'.join(code.splitlines()[:tree.body[-1].lineno-1])
                for node in tree.body:
                    if isinstance(node, ast.Assign) and any(getattr(x, 'id', '') == 'STUDENT_WORKER_ENTRY' for x in node.targets):
                        entry = ast.literal_eval(node.value)
            compile('\n\n'.join(roles[r] for r in ['settings','prompts','setup','data','metrics','student_functions'])+entry,
                    'standalone-worker', 'exec')
        self.assertEqual(ns['training_budget'](4743)['effective_total_optimizer_steps'], 1779)
        self.assertEqual(ns['training_budget'](4743)['ddp_padding_examples'], 1)

    def test_builder_appends_targets_keeps_every_gold_and_repeats_only_when_exhausted(self):
        ns = load(); rows, sup = synthetic_rows(ns); original = copy.deepcopy(sup)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'teacher.jsonl'; path.write_text('{}\n'); ns['TEACHER_FULL_PATH'] = str(path)
            with contextlib.redirect_stdout(io.StringIO()):
                examples, info, _ = ns['build_evidence_first_examples'](sup)
                again, audit, _ = ns['build_evidence_first_examples'](sup)
            self.assertEqual(examples, again); self.assertEqual(info, audit)
            self.assertEqual(len(examples), 23)  # 16 Gold + round(16*0.3/0.7)=7.
            self.assertEqual(info['label_only_example_count'], 16)
            self.assertEqual(info['combined_target_count'], 7)
            self.assertEqual(info['selected_low_slots'], 0)
            self.assertEqual(info['repeated_slots_after_all_unique_exhausted'], 0)
            seen_label = []; by_id = {r['id']: r for r in rows}
            for source_id, (system, user, target) in zip(info['ordered_source_ids'], examples):
                self.assertEqual(target.splitlines()[-1], by_id[source_id]['gold'])
                self.assertNotIn(by_id[source_id]['gold'], user)
                if '<LABELS>' in target:
                    self.assertEqual(system, ns['EVIDENCE_FIRST_SYSTEM'])
                else:
                    seen_label.append(source_id); self.assertEqual(system, ns['LABEL_SYSTEM'])
            self.assertEqual(sorted(seen_label), list(range(16)))
            with contextlib.redirect_stdout(io.StringIO()):
                _, sparse, _ = ns['build_evidence_first_examples']({0: sup[0]})
            self.assertEqual(sparse['combined_target_count'], 7)
            self.assertEqual(sparse['selected_high_unique'], 1)
            self.assertEqual(sparse['repeated_slots_after_all_unique_exhausted'], 6)
        self.assertEqual(sup, original)

    def test_weighted_token_loss_matches_v3_and_differs_from_additive_v31(self):
        ns = load(); torch.manual_seed(11)
        logits = torch.randn(2, 7, 6, requires_grad=True)
        labels = torch.tensor([[-100, 1, 2, 3, 4, 5, 1],[-100, 2, 3, 4, -100, -100, -100]])
        groups = torch.tensor([[0, 2, 2, 2, 1, 1, 1],[0, 1, 1, 1, 0, 0, 0]])
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1,6), labels[:,1:].reshape(-1),
                                               ignore_index=-100, reduction='none').view(2,6)
        weights = groups[:,1:].eq(1)*8.+groups[:,1:].eq(2)*1.
        expected = ((ce*weights).sum(1)/weights.sum(1)).mean()
        loss, _ = ns['weighted_example_loss'](logits, labels, groups, 8., 1.)
        torch.testing.assert_close(loss, expected)
        (loss).backward(); global_gradient = logits.grad.clone(); logits.grad.zero_()
        for rank in range(2):
            local, _ = ns['weighted_example_loss'](logits[rank:rank+1], labels[rank:rank+1], groups[rank:rank+1],8.,1.)
            (local/2).backward()
        torch.testing.assert_close(logits.grad, global_gradient)

    def test_padding_exposure_audit_allows_one_extra_slot_and_rejects_missing(self):
        ns = load(); budget = ns['training_budget'](23)
        def part(exposure):
            counts = [sum(exposure), 0, 3*sum(exposure), 0, sum(exposure), 4*sum(exposure), 0, sum(exposure)]
            return {'statistics': [[1.,0.,0.,1.],[1.,0.,1.,1.]], 'counts': counts,
                    'exposure': exposure, 'train_epoch_seconds': 2., 'rank': 0}
        exposure = [2]+[1]*22
        record = ns['summarize_training_epoch']([part(exposure)],1,0,3,budget)
        self.assertTrue(record['budget_pass']); self.assertEqual(record['padding_slot_exposures'],1)
        exposure[1] = 0; exposure[0] = 3
        record = ns['summarize_training_epoch']([part(exposure)],1,0,3,budget)
        self.assertFalse(record['budget_pass'])

    def test_epoch_callback_counts_padding_tokens_and_combined_examples(self):
        ns=load();ns['notebook_reporting']=lambda:False
        ns['gpu_metrics']=lambda:dict(gpu_peak_allocated_gb=1.,gpu_peak_reserved_gb=2.,cpu_rss_gb=.1)
        trainer=ns['EvidenceFirstTrainer'](audit_slot_count=23)
        encoded=[]
        for i in range(23):
            has_aux=i%3==0
            encoded.append(dict(input_ids=[1,1,2,3],attention_mask=[1]*4,labels=[-100,1,2,3],
                group_ids=[0,2,1,1] if has_aux else [0,1,1,1],
                label_token_count=2 if has_aux else 3,aux_token_count=int(has_aux),slot_index=i))
        callback=ns['TrainingAuditCallback']();callback.trainer=trainer
        callback.report={'preflight':{'expected_budget':ns['training_budget'](23)},'epochs':[]}
        callback.slot_tokens=[[x['label_token_count'],x['aux_token_count'],1,4] for x in encoded]
        callback.slot_combined=[int(x['aux_token_count']>0) for x in encoded]
        state=SimpleNamespace(global_step=0,epoch=0.,is_world_process_zero=True)
        class Model:
            training=True
            def __call__(self,input_ids,attention_mask):
                return SimpleNamespace(logits=torch.zeros(len(input_ids),4,4,requires_grad=True))
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(output_dir=str(Path(d)/'trainer'))
            callback.on_epoch_begin(args,state,None)
            trainer.compute_loss(Model(),ns['ResponseCollator'](CharTokenizer())(encoded+[encoded[0]]))
            state.global_step=3;state.epoch=1.
            with contextlib.redirect_stdout(io.StringIO()):callback.on_epoch_end(args,state,None)
            saved=json.loads((Path(d)/'training_audit.json').read_text())['epochs'][0]
            self.assertTrue(saved['budget_pass']);self.assertTrue(saved['token_budget_pass'])
            self.assertEqual(saved['examples_seen'],24)
            self.assertEqual(saved['combined_examples_seen'],9)

    def test_actual_accelerate_two_rank_sharding_matches_default_budget(self):
        try:
            from accelerate.data_loader import BatchSamplerShard
        except ImportError:
            self.skipTest('Accelerate unavailable locally; no package installation for this check')
        from collections import Counter
        ns=load();sampler=torch.utils.data.BatchSampler(range(4743),batch_size=1,drop_last=False)
        shards=[list(BatchSamplerShard(sampler,num_processes=2,process_index=rank,
                                      split_batches=False,even_batches=True)) for rank in range(2)]
        budget=ns['training_budget'](4743)
        self.assertEqual([len(s) for s in shards],[budget['batches_per_rank_per_epoch']]*2)
        counts=Counter(i for shard in shards for batch in shard for i in batch)
        self.assertEqual(len(counts),4743)
        self.assertEqual(sum(counts.values()),4744)
        self.assertEqual(sum(c-1 for c in counts.values()),1)

    def test_generation_is_identical_in_both_versions_and_has_no_gold_input(self):
        ns = load(); rows, sup = synthetic_rows(ns); tok = GenerationTokenizer()
        target = ns['format_aux'](sup[0]['supervision'])+'\n<LABELS>\n'+rows[0]['gold']
        class Model:
            training = True; device = torch.device('cpu')
            def eval(self): self.training=False
            def train(self): self.training=True
            def generate(self,input_ids,attention_mask,**kwargs):
                self.prompt=tok.decode(input_ids[0].tolist())
                return torch.cat([input_ids,torch.tensor([[ord(c) for c in target+tok.eos_token]]*len(input_ids))],1)
        m=Model(); pred=ns['predict_labels'](m,tok,rows[:2],'evidence_first')
        self.assertEqual(pred,[r['gold'] for r in rows[:2]])
        self.assertNotIn(rows[0]['gold'],m.prompt)
        self.assertEqual(ns['generation_summary'](rows[:2])['valid_final_label_count'],2)

    @unittest.skipUnless(TEACHER.exists(), 'Local Teacher unavailable')
    def test_real_appended_pool_budget_and_token_preflight(self):
        ns=load();tok=real_tokenizer();prepared={}
        for split,suffix in [('train','train'),('val','validation'),('test','test')]:
            path=ROOT.parent/f'data/sudo/data/reviews/beer-com-reviews_{suffix}.csv'
            prepared[split]=[ns['make_row'](i,row) for i,row in enumerate(pd.read_csv(path).to_dict('records'))]
        ns.update(prepared=prepared,TEACHER_FULL_PATH=str(TEACHER),MAX_INPUT_TOKENS=2048,MAX_TRAIN_TOKENS=2560)
        with contextlib.redirect_stdout(io.StringIO()):
            sup=ns['import_full_rationales']();examples,info,_=ns['build_evidence_first_examples'](sup)
        self.assertEqual(len(examples),4743)
        self.assertEqual((info['selected_high_unique'],info['selected_low_unique']),(1153,270))
        self.assertEqual(info['unique_gold_source_pairs'],3320)
        self.assertEqual(info['repeated_slots_after_all_unique_exhausted'],0)
        self.assertEqual(info['effective_total_optimizer_steps'],1779)
        self.assertNotIn('balanced_evidence_ids',ns)
        encoded=[ns['tokenized_example'](tok,*ex) for ex in examples]
        self.assertLessEqual(max(x['label_token_count']+x['aux_token_count'] for x in encoded),384)
        for split in ['val','test']:
            ns['report_prompt_lengths']('V7 '+split,tok,prepared[split],task='evidence_first')
        print('\nV7 V3-style preflight:',len(encoded),'examples; combined',info['combined_target_count'],
              'updates',info['effective_total_optimizer_steps'],'max total',max(len(x['input_ids']) for x in encoded))


if __name__=='__main__': unittest.main()
