"""CPU tests of actual embedded Student code; no model downloads or full training."""
import ast
import collections
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

EXPERIMENTS=Path(__file__).resolve().parents[1]/'experiments' / 'training'
RUNTIME=EXPERIMENTS.parent/'resources'/'student_enhancements.py'


class CharTokenizer:
    is_fast=True; eos_token='§';pad_token_id=0
    def __call__(self,text,return_offsets_mapping=False,**kwargs):
        result={'input_ids':[ord(ch)%127 for ch in text]}
        if return_offsets_mapping:result['offset_mapping']=[(i,i+1) for i in range(len(text))]
        return result
    def apply_chat_template(self,messages,**kwargs):
        return '\n'.join(m['content'] for m in messages)+'\nASSISTANT:\n'
    def get_vocab(self):return {chr(i):i for i in range(127)}
    def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)


class TrainerStub:
    def __init__(self,*args,**kwargs):
        self.args=SimpleNamespace(device=torch.device('cpu'))
        self.state=SimpleNamespace(global_step=0)
        self.logged=[]
    def log(self,logs,start_time=None):self.logged.append(dict(logs))


def distributed_diagnostic_worker(rank,folder):
    from datetime import timedelta
    torch.distributed.init_process_group('gloo',init_method=(Path(folder)/'rendezvous').as_uri(),
        rank=rank,world_size=2,timeout=timedelta(seconds=15))
    try:
        ns,_,_=load_helpers(trainer_base=TrainerStub);trainer=ns['EnhancementTrainer']()
        column=ns['DIAGNOSTIC_NAMES'].index('objective')
        trainer._diagnostic_window[0,column]=6. if rank==0 else 9.
        trainer._diagnostic_window[1,column]=2. if rank==0 else 1.
        trainer.state.global_step=2;trainer.log({'loss':5.})
        (Path(folder)/f'rank{rank}.json').write_text(json.dumps(trainer.logged[-1]))
    finally:torch.distributed.destroy_process_group()


def load_helpers(strategy='rationale',trainer_base=object,version=4):
    tag=str(version).replace('.','_')
    path=EXPERIMENTS/f'SUDO_Student_{"Rationale" if strategy=="rationale" else "LabelFirst"}_V{tag}.ipynb'
    n=json.loads(path.read_text());source='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
    wanted={'numeric_gold','render_label','gold_line','shorten_review','make_row','signature','sample_mix',
            'configure_student_prompts','messages','chat_prompt','tokenized_example',
            'label_user','label_first_user','rationale_user','rationale_example'}
    ns=dict(torch=torch,Trainer=trainer_base,random=random,hashlib=hashlib,json=json,math=math,np=np,
            re=re,os=os,Path=Path,gc=__import__('gc'),time=__import__('time'),
            STRATEGY=strategy,STUDENT_VERSION=version,ACTIVE_LABEL_FORMAT='semantic',
            TEACHER_CONDITION='gold',TEACHER_SUPERVISION='evidence',MAX_EVIDENCE_WORDS=14,
            ASPECTS=['appearance','aroma','palate','taste'],NUM_TO_SEM={1:'R1',-1:'R2',0:'SAME',None:'MISSING'},
            MAX_REVIEW_CHARS=None,MAX_INPUT_TOKENS=2048,MAX_TRAIN_TOKENS=2560,SEED=42,
            SWAP_FRACTION=0.,LABEL_FRACTION=.7,CURRICULUM={'enabled':True,'start_strength':.6},
            CLEANING={'mode':'off','retain_fraction':1.},BRIDGE={'mode':'off','pairs':0,'task_scale':.1},
            NUM_GPUS=2,TRAIN_BATCH_SIZE=1,GRAD_ACCUM_STEPS=4,SECTION_ALPHA=None,
            LABEL_TOKEN_WEIGHT=8.,AUX_TOKEN_WEIGHT=1.,SECTION_LOSS=strategy=='label_first',
            TRAIN={'epochs':{strategy:3}},ROOT=Path('/unused'),REFERENCE_CHECKPOINT_PATH=None,
            SCORING_CACHE_PATH=None,STUDENT_MODEL='Qwen/Qwen3-1.7B',QUANT_4BIT=True,
            EVAL={'batch_size':1,'loss_samples':128,'max_new_tokens':40,'print_samples':2},DATA_HASH='data-hash')
    ns['write_json']=lambda path,obj:Path(path).write_text(json.dumps(obj))
    ns['version']=lambda package:'test-version'
    nodes=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name in wanted]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'notebook_helpers','exec'),ns)
    exec(compile(RUNTIME.read_text(),str(RUNTIME),'exec'),ns)
    ns['configure_student_prompts']()
    ns['required']={'reviewText_1','reviewText_2',*ns['ASPECTS']}
    rows=[]
    for i in range(10):
        raw={'reviewText_1':'bright amber. unpleasant citrus. silky body. sweet flavor.',
             'reviewText_2':'pale gold. delightful citrus. thin body. bitter flavor.',
             'appearance':1,'aroma':-1,'palate':0,'taste':None}
        rows.append(ns['make_row'](i,raw))
    ns['prepared']={'train':rows}
    supervision={r['id']:{'priority':'high' if r['id']<7 else 'low','supervision':{
        'appearance':{'review_1':'bright amber','review_2':'pale gold'},
        'aroma':{'review_1':'unpleasant citrus','review_2':'delightful citrus'},
        'palate':{'review_1':'silky body','review_2':'thin body'},
        'taste':{'review_1':'NONE','review_2':'bitter flavor'}}} for r in rows}
    ns['find_teacher_file']=lambda *args:Path('/teacher.jsonl')
    ns['TEACHER_FULL_PATH']='/teacher.jsonl'
    ns['file_digest']=lambda *args:'teacher-digest'
    return ns,supervision,CharTokenizer()


class EnhancementsTests(unittest.TestCase):
    def test_all_eight_notebooks_defaults_and_embedded_worker_compile(self):
        for v in (4,5,6,'6.1'):
            for method in ('Rationale','LabelFirst'):
                tag=str(v).replace('.','_')
                path=EXPERIMENTS/f'SUDO_Student_{method}_V{tag}.ipynb';nb=json.loads(path.read_text())
                pieces=[]
                for i,c in enumerate(nb['cells']):
                    if c['cell_type']!='code':continue
                    code=''.join(c['source']);compile(code,f'{path}:cell{i}','exec')
                    self.assertFalse(c['outputs'])
                    role=c['metadata']['sudo_role']
                    if role in ('settings','prompts','setup','data','metrics','student_functions','enhancements'):
                        pieces.append(re.sub(r'remember_worker_cell\([\'\"][^\'\"]+[\'\"]\)\s*$','',code))
                    if role=='settings':
                        ns={}
                        nodes=[x for x in ast.parse(code).body if isinstance(x,ast.Assign) and all(isinstance(t,ast.Name) for t in x.targets) and isinstance(x.value,(ast.Constant,ast.Dict,ast.List))]
                        exec(compile(ast.Module(body=nodes,type_ignores=[]),'settings','exec'),ns)
                        self.assertEqual(ns['STUDENT_MODEL'],'Qwen/Qwen3-1.7B')
                        self.assertEqual(ns['TRAIN']['epochs'],{'rationale' if method=='Rationale' else 'label_first':3})
                        self.assertEqual(ns['TRAIN']['max_input_tokens'],2048)
                        self.assertEqual(ns['SWAP_FRACTION'],0.)
                compile('\n\n'.join(pieces),f'{path}:worker','exec')

    def test_v61_disables_cleaning_and_bridge_off_matches_v4_training_examples(self):
        for strategy in ('rationale','label_first'):
            ns4,sup,tok=load_helpers(strategy)
            ns,_,_=load_helpers(strategy,version='6.1')
            title='Rationale' if strategy=='rationale' else 'LabelFirst'
            nb=json.loads((EXPERIMENTS/f'SUDO_Student_{title}_V6_1.ipynb').read_text())
            cells={c['metadata']['sudo_role']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
            assignments=[x for x in ast.parse(cells['settings']).body
                         if isinstance(x,ast.Assign) and all(isinstance(t,ast.Name) for t in x.targets) and isinstance(x.value,(ast.Constant,ast.Dict,ast.List))]
            settings={}
            exec(compile(ast.Module(body=assignments,type_ignores=[]),'v61_settings','exec'),settings)
            self.assertEqual(settings['STUDENT_VERSION'],'6.1')
            self.assertIsNone(settings['REFERENCE_CHECKPOINT_PATH'])
            self.assertNotIn('CLEANING',settings)
            self.assertEqual(settings['BRIDGE'],{'mode':'evidence','pairs':256,'task_scale':.1})
            # Execute actual generated setup resolution, including a stale H3 value.
            ns.update(settings);ns['CLEANING']={'mode':'score','retain_fraction':.6}
            resolved=cells['setup'].split('RUN_STRATEGIES=[STRATEGY]',1)[1].split('assert torch.cuda.is_available()',1)[0]
            exec('RUN_STRATEGIES=[STRATEGY]'+resolved,ns)
            self.assertEqual(ns['CLEANING'],{'mode':'off','retain_fraction':1.})
            self.assertEqual(ns['BRIDGE']['mode'],'evidence')
            ns['BRIDGE']['mode']='off'
            with contextlib.redirect_stdout(io.StringIO()):
                records4,_=ns4['build_training_records'](sup,tok)
                records,_=ns['build_training_records'](sup,tok)
            self.assertEqual(records,records4)
            self.assertEqual([ns['encode_record'](tok,r) for r in records],
                             [ns4['encode_record'](tok,r) for r in records4])

    def test_v61_scores_curriculum_with_base_only_and_keeps_all_auxiliary_tokens(self):
        for strategy in ('rationale','label_first'):
            ns,sup,tok=load_helpers(strategy,version='6.1')
            with contextlib.redirect_stdout(io.StringIO()):records,_=ns['build_training_records'](sup,tok)
            records=[next(r for r in records if r['task'] in ('combined','evidence'))]
            encoded=[ns['encode_record'](tok,r) for r in records]
            calls=[]
            class Model:
                device=torch.device('cpu')
                config=SimpleNamespace(use_cache=False)
                def eval(self):return self
                def __call__(self,input_ids,**kwargs):
                    return SimpleNamespace(logits=torch.zeros(*input_ids.shape,127))
            def load(adapter,train=False):
                calls.append(adapter);return Model(),tok
            ns['load_student']=load
            with tempfile.TemporaryDirectory() as folder:
                ns['ROOT']=Path(folder)
                scores,info=ns['score_records'](tok,records,encoded)
                ns['apply_scores'](records,encoded,scores)
            self.assertEqual(calls,[None])
            self.assertEqual(info['required_phases'],['reference'])  # This phase uses frozen base.
            self.assertTrue(all(k==int(label!=-100)
                                for k,label in zip(encoded[0]['keep_mask'],encoded[0]['labels'])))

    def test_v61_bridge_replay_match_budget_and_always_target_joint_four_labels(self):
        for strategy in ('rationale','label_first'):
            ns,sup,tok=load_helpers(strategy,version='6.1')
            ns['CURRICULUM']['enabled']=False
            ns['BRIDGE']={'mode':'evidence','pairs':3,'task_scale':.1}
            arms=[]
            with tempfile.TemporaryDirectory() as folder:
                ns['ROOT']=Path(folder)
                for arm in ('evidence','replay'):
                    ns['BRIDGE']['mode']=arm
                    with contextlib.redirect_stdout(io.StringIO()):
                        records,info=ns['build_training_records'](sup,tok)
                        payload=ns['prepare_enhancement_payload'](tok,records,info)
                    extra=[r for r in records if r['task'] in ('bridge','replay')]
                    self.assertEqual(len(extra),3)
                    for r in extra:
                        self.assertEqual(r['example'][2],ns['prepared']['train'][r['source_id']]['gold'])
                        self.assertNotIn(r['example'][2],r['example'][1])
                        self.assertEqual('Teacher evidence:' in r['example'][1],arm=='evidence')
                    self.assertEqual(payload['context']['version'],'6.1')
                    self.assertEqual(payload['context']['cleaning']['mode'],'off')
                    self.assertTrue(all(k==int(label!=-100) for item in payload['encoded']
                                        for k,label in zip(item['keep_mask'],item['labels'])))
                    arms.append(payload['context'])
            self.assertEqual(arms[0]['paired_control']['fingerprint'],arms[1]['paired_control']['fingerprint'])
            self.assertEqual(arms[0]['budget'],arms[1]['budget'])

    def test_swap_involution_and_fraction_boundaries_without_extra_examples(self):
        for strategy in ('rationale','label_first'):
            ns,sup,tok=load_helpers(strategy);row=ns['prepared']['train'][0];original=copy.deepcopy(row)
            swapped=ns['swap_label_row'](row)
            self.assertEqual(swapped['gold'],'appearance=R2 aroma=R1 palate=SAME taste=MISSING')
            self.assertEqual(ns['swap_label_row'](swapped),original)
            self.assertEqual(row,original)
            for fraction,count in ((0.,0),(.3,3),(1.,10)):
                ns['SWAP_FRACTION']=fraction
                with contextlib.redirect_stdout(io.StringIO()):records,info=ns['build_training_records'](sup,tok)
                self.assertEqual(info['swapped_label_count'],count)
                self.assertEqual(len(records),14)
                self.assertEqual(sum(r['orientation']=='swapped' for r in records),count)
                self.assertTrue(all(r['orientation']=='original' for r in records if r['task']!='label'))

    def test_full_target_groups_and_cleaning_protect_structure_none_labels_eos(self):
        ns,sup,tok=load_helpers('label_first')
        with contextlib.redirect_stdout(io.StringIO()):records,_=ns['build_training_records'](sup,tok)
        combined=next(r for r in records if r['task']=='combined')
        item=ns['encode_record'](tok,combined)
        label_ids=[i for i,g in zip(item['input_ids'],item['group_ids']) if g==1]
        self.assertEqual(tok.decode(label_ids),ns['prepared']['train'][0]['gold'])
        self.assertEqual(item['group_ids'][-1],2)  # LF EOS convention preserved.
        self.assertTrue(any(item['lexical_mask']))
        start=sum(x==-100 for x in item['labels']);lex=item['lexical_mask'][start:]
        keep=ns['cleaning_mask'](lex,list(range(len(lex))),0.,'score',42)
        self.assertTrue(all(k==1 for k,l in zip(keep,lex) if not l))
        self.assertTrue(all(k==0 for k,l in zip(keep,lex) if l))
        full=ns['cleaning_mask'](lex,[0.]*len(lex),1.,'score',42)
        self.assertEqual(full,[1]*len(lex))
        self.assertEqual(len(item['input_ids']),len(item['labels']))

    def test_h1_parity_with_original_coefficient_and_cleaning_does_not_change_alpha(self):
        ns,_,_=load_helpers('label_first');torch.manual_seed(4)
        logits=torch.randn(2,8,9,requires_grad=True)
        labels=torch.tensor([[-100,1,2,3,4,5,6,7],[-100,2,3,4,5,6,7,8]])
        groups=torch.tensor([[0,1,1,1,2,2,2,2],[0,1,1,1,1,1,1,2]])
        keep=torch.ones_like(labels,dtype=torch.float);combined=torch.tensor([True,False]);scales=torch.ones(2)
        loss,_=ns['enhanced_loss'](logits,labels,groups,keep,combined,scales,'label_first',False,.5,8.,1.)
        ce=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,9),labels[:,1:].reshape(-1),reduction='none').view(2,-1)
        weights=torch.where(groups[:,1:]==1,8.,1.)
        expected=((ce*weights).sum(1)/weights.sum(1)).mean()
        self.assertTrue(torch.allclose(loss,expected,atol=1e-6))
        ai=24/(24+4)
        fixed,_=ns['enhanced_loss'](logits,labels,groups,keep,combined,scales,'label_first',True,ai,8.,1.)
        self.assertTrue(torch.allclose(fixed,expected,atol=1e-6))
        fixed.backward();self.assertTrue(torch.isfinite(logits.grad).all())
        keep[0,5:]=0
        masked,_=ns['enhanced_loss'](logits.detach(),labels,groups,keep,combined,scales,'label_first',True,.7,8.,1.)
        target=.7*ce[0,:3].mean()+.3*ce[0,3:4].mean()
        self.assertTrue(torch.allclose(masked,(target+expected*2-(ce[0]*weights[0]).sum()/weights[0].sum())/2,atol=1e-6))

    def test_curriculum_keeps_gold_locations_and_same_slot_multiset_per_epoch(self):
        ns,_,_=load_helpers()
        items=[{'is_auxiliary':i%2,'difficulty':float(i) if i%2 else None,'slot_id':str(i)} for i in range(11)]
        plain,pad=ns['curriculum_order'](items,0,42,0.,8)
        ordered,pad2=ns['curriculum_order'](items,0,42,1.,8)
        self.assertEqual(pad,pad2);self.assertEqual(len(ordered),16)
        self.assertEqual(collections.Counter(plain),collections.Counter(ordered))
        self.assertEqual([i for i in ordered[:11] if not items[i]['is_auxiliary']],
                         [i for i in plain[:11] if not items[i]['is_auxiliary']])
        self.assertEqual([i for i in ordered[:11] if items[i]['is_auxiliary']],[1,3,5,7,9])
        self.assertEqual(ordered,ns['curriculum_order'](items,0,42,1.,8)[0])
        self.assertNotEqual(ordered,ns['curriculum_order'](items,1,42,1.,8)[0])

    def test_one_accelerate_sharding_layer_and_set_epoch(self):
        from accelerate import Accelerator
        from accelerate.data_loader import prepare_data_loader
        accelerator=Accelerator(cpu=True)
        ns,_,_=load_helpers();ns['CURRICULUM']['start_strength']=1.
        items=[{'is_auxiliary':i%2,'difficulty':float(i) if i%2 else None,'slot_id':str(i)} for i in range(11)]
        with tempfile.TemporaryDirectory() as folder:
            shards=[];samplers=[]
            for rank in range(2):
                sampler=ns['CurriculumSampler'](items,42,3,folder);samplers.append(sampler)
                loader=torch.utils.data.DataLoader(list(range(11)),batch_size=1,sampler=sampler)
                shard=prepare_data_loader(loader,num_processes=2,process_index=rank,put_on_device=False)
                shard.set_epoch(1);self.assertEqual(sampler.epoch,1)
                shards.append([int(x.item()) for x in shard])
            expected=list(samplers[0]);interleaved=[x for pair in zip(*shards) for x in pair]
            self.assertEqual(interleaved,expected)
            self.assertEqual(len(shards[0]),8)
            self.assertEqual(len(shards[1]),8)

    def test_repeated_teacher_quota_has_unique_slot_ids(self):
        ns,sup,tok=load_helpers()
        scarce={0:sup[0]}
        with contextlib.redirect_stdout(io.StringIO()):records,info=ns['build_training_records'](scarce,tok)
        self.assertEqual(len({r['slot_id'] for r in records}),len(records))
        self.assertEqual(info['repeated_slots_after_all_unique_exhausted'],3)
        self.assertEqual(sum(r['task']=='evidence' for r in records),4)

    def test_full_target_alignment_with_local_qwen_bpe(self):
        from tokenizers import Tokenizer
        path=next((EXPERIMENTS.parents[1]/'results'/'student').glob('*/checkpoint-best-*/tokenizer.json'),None)
        if path is None:self.skipTest('No local Qwen tokenizer artifact.')
        try:backend=Tokenizer.from_file(str(path))
        except Exception as exc:self.skipTest(f'Local tokenizer requires compatible tokenizers library: {exc}')
        class QwenTokenizer(CharTokenizer):
            eos_token='<|im_end|>'
            def __call__(self,text,return_offsets_mapping=False,**kwargs):
                encoded=backend.encode(text,add_special_tokens=False)
                out={'input_ids':encoded.ids}
                if return_offsets_mapping:out['offset_mapping']=encoded.offsets
                return out
            def decode(self,ids,**kwargs):return backend.decode(ids,skip_special_tokens=False)
            def get_vocab(self):return backend.get_vocab()
        ns,sup,_=load_helpers('label_first');tok=QwenTokenizer()
        with contextlib.redirect_stdout(io.StringIO()):records,_=ns['build_training_records'](sup,tok)
        record=next(r for r in records if r['task']=='combined');item=ns['encode_record'](tok,record)
        label=tok.decode([t for t,g in zip(item['input_ids'],item['group_ids']) if g==1])
        self.assertEqual(label,record['example'][2].split('\n')[0])
        lexical=tok.decode([t for t,m in zip(item['input_ids'],item['lexical_mask']) if m])
        self.assertIn('bright amber',lexical)
        for protected in ('NONE','Review','EVIDENCE','appearance','aroma','taste'):
            self.assertNotIn(protected,lexical)
        self.assertEqual(item['group_ids'][-1],2)

    def test_scoring_causal_shift_cache_and_protected_cleaning(self):
        ns,sup,tok=load_helpers('label_first')
        with contextlib.redirect_stdout(io.StringIO()):records,_=ns['build_training_records'](sup,tok)
        records=[next(r for r in records if r['task']=='combined')]
        encoded=[ns['encode_record'](tok,r) for r in records]
        ns['CLEANING']={'mode':'score','retain_fraction':.6};ns['REFERENCE_CHECKPOINT_PATH']='/reference'
        ns['reference_identity']=lambda path,**kwargs:{'path':path,'model':'same-model'}
        ns['AutoTokenizer']=SimpleNamespace(from_pretrained=lambda *a,**k:tok)
        ns['version']=lambda package:'test-version'
        ns['write_json']=lambda p,obj:Path(p).write_text(json.dumps(obj))
        calls=[]
        class FrozenModel:
            device=torch.device('cpu');config=SimpleNamespace(use_cache=False)
            def eval(self):return self
            def __call__(self,input_ids,**kwargs):
                return SimpleNamespace(logits=torch.zeros((*input_ids.shape,127)))
        def load(adapter,train=False):
            calls.append(adapter);self.assertFalse(train);return FrozenModel(),tok
        ns['load_student']=load
        with tempfile.TemporaryDirectory() as folder,patch.object(torch.cuda,'empty_cache'):
            ns['ROOT']=Path(folder)
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                scores,info=ns['score_records'](tok,records,encoded)
                cached,hit=ns['score_records'](tok,records,encoded)
            self.assertEqual(calls,[None,'/reference'])
            self.assertFalse(info['cache_hit']);self.assertTrue(hit['cache_hit']);self.assertEqual(scores,cached)
            entry=scores[records[0]['slot_id']]
            self.assertTrue(all(abs(x-math.log(127))<1e-5 for x in entry['reference']))
            self.assertEqual(len(entry['reference']),sum(x!=-100 for x in encoded[0]['labels']))
            counts=ns['apply_scores'](records,encoded,scores)
            self.assertLess(counts['retained_lexical_tokens'],counts['lexical_tokens'])
            for k,l,y in zip(encoded[0]['keep_mask'],encoded[0]['lexical_mask'],encoded[0]['labels']):
                if y!=-100 and not l:self.assertEqual(k,1)
            ns['REFERENCE_CHECKPOINT_PATH']=None
            with self.assertRaisesRegex(ValueError,'REFERENCE_CHECKPOINT_PATH'):
                ns['score_records'](tok,records,encoded)

    def test_budget_padding_and_fingerprint_ignore_runtime_only_fields(self):
        ns,sup,tok=load_helpers('label_first')
        ns['CURRICULUM']['enabled']=False
        ns['score_records']=lambda *args:({}, {'key':'frozen-key','cache_hit':False,'seconds':4.})
        ns['write_json']=lambda p,obj:Path(p).write_text(json.dumps(obj))
        with tempfile.TemporaryDirectory() as folder:
            ns['ROOT']=Path(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                records,info=ns['build_training_records'](sup,tok)
                payload=ns['prepare_enhancement_payload'](tok,records,info)
            budget=payload['context']['budget']
            self.assertEqual(budget['padding_slots_per_epoch'],2)
            self.assertEqual(budget['total_optimizer_steps'],6)
            first=ns['payload_fingerprint']()
            payload['context']['scoring'].update(cache_hit=True,seconds=0.)
            ns['write_json'](ns['ROOT']/'enhancement_payload.json',payload)
            self.assertEqual(ns['payload_fingerprint'](),first)
            payload['encoded'][0]['keep_mask'][-1]=0
            ns['write_json'](ns['ROOT']/'enhancement_payload.json',payload)
            self.assertNotEqual(ns['payload_fingerprint'](),first)

    def test_bridge_and_replay_use_same_ids_gold_exposure_scale_and_example_count(self):
        for strategy in ('rationale','label_first'):
            ns,sup,tok=load_helpers(strategy);ns['BRIDGE']={'mode':'evidence','pairs':3,'task_scale':.1}
            with contextlib.redirect_stdout(io.StringIO()):evidence,ei=ns['build_training_records'](sup,tok)
            ns['BRIDGE']['mode']='replay'
            with contextlib.redirect_stdout(io.StringIO()):replay,ri=ns['build_training_records'](sup,tok)
            self.assertEqual(ei['bridge']['selected_ids'],ri['bridge']['selected_ids'])
            self.assertEqual(len(evidence),len(replay))
            e={r['source_id']:r for r in evidence if r['task']=='bridge'}
            r={r['source_id']:r for r in replay if r['task']=='replay'}
            self.assertEqual(set(e),set(r));self.assertEqual(len(e),3)
            for i in e:
                self.assertEqual(e[i]['example'][2],r[i]['example'][2])
                self.assertEqual(e[i]['task_scale'],r[i]['task_scale'])
                self.assertIn('Teacher evidence:',e[i]['example'][1])
                self.assertNotIn('Teacher evidence:',r[i]['example'][1])
                self.assertNotIn(ns['prepared']['train'][i]['gold'],e[i]['example'][1])

    def test_cleaning_rank_and_random_control_have_same_quota_and_preserve_context(self):
        ns,_,_=load_helpers();lex=[0,1,1,0,1,1,1,0];scores=[0.,1.,5.,0.,3.,4.,2.,0.]
        keep=ns['cleaning_mask'](lex,scores,.6,'score',42)
        self.assertEqual([i for i,l in enumerate(lex) if l and keep[i]],[2,4,5])
        random_keep=ns['cleaning_mask'](lex,scores,.6,'random',42)
        self.assertEqual(sum(k for k,l in zip(keep,lex) if l),sum(k for k,l in zip(random_keep,lex) if l))
        self.assertEqual(len(keep),len(lex))

    def test_scoring_cache_phase_transitions_and_repairs_match_fresh(self):
        ns,sup,tok=load_helpers('label_first')
        with contextlib.redirect_stdout(io.StringIO()):all_records,_=ns['build_training_records'](sup,tok)
        records=[next(r for r in all_records if r['task']=='combined')]
        def encode():return [ns['encode_record'](tok,r) for r in records]
        ns['REFERENCE_CHECKPOINT_PATH']='/reference'
        ns['reference_identity']=lambda path,**kw:{'path':path,'files':{'weights':'frozen'}}
        ns['AutoTokenizer']=SimpleNamespace(from_pretrained=lambda *a,**k:tok)
        calls=[]
        class Frozen:
            device=torch.device('cpu');config=SimpleNamespace(use_cache=False)
            def eval(self):return self
            def __call__(self,input_ids,**kwargs):return SimpleNamespace(logits=torch.zeros((*input_ids.shape,127)))
        def load(adapter,train=False):calls.append(adapter);return Frozen(),tok
        ns['load_student']=load
        for before,after in (('off','score'),('score','off'),('random','score')):
            with self.subTest(transition=(before,after)),tempfile.TemporaryDirectory() as folder,patch.object(torch.cuda,'empty_cache'):
                ns['ROOT']=Path(folder);calls.clear()
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    ns['CLEANING']={'mode':before,'retain_fraction':.6}
                    first,_=ns['score_records'](tok,records,encode())
                    first_encoded=encode();ns['apply_scores'](records,first_encoded,first)
                    ns['CLEANING']['mode']=after
                    cached,info=ns['score_records'](tok,records,encode())
                    reused_encoded=encode();ns['apply_scores'](records,reused_encoded,cached)
                    (ns['ROOT']/'scoring_cache.json').unlink()
                    fresh,_=ns['score_records'](tok,records,encode())
                    fresh_encoded=encode();ns['apply_scores'](records,fresh_encoded,fresh)
                self.assertEqual(cached,fresh)
                self.assertEqual(reused_encoded[0]['keep_mask'],fresh_encoded[0]['keep_mask'])
                self.assertEqual(first_encoded[0]['difficulty'],reused_encoded[0]['difficulty'])
                self.assertEqual(info['cache_hit'],before!='off' or after=='off')
                # Corrupted or incomplete phases must be recomputed, not accepted by key alone.
                artifact=json.loads((ns['ROOT']/'scoring_cache.json').read_text())
                slot=records[0]['slot_id'];artifact['scores'][slot]['reference']=[float('nan')]
                ns['write_json'](ns['ROOT']/'scoring_cache.json',artifact)
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    repaired,status=ns['score_records'](tok,records,encode())
                self.assertFalse(status['cache_hit']);self.assertEqual(repaired,fresh)

    def test_reference_requires_explicit_strategy_and_supports_run_manifest(self):
        ns,_,_=load_helpers()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);adapter=root/'adapter';adapter.mkdir()
            (adapter/'adapter_model.safetensors').write_bytes(b'test-weights')
            (adapter/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':ns['STUDENT_MODEL']}))
            with contextlib.redirect_stdout(io.StringIO()):identity=ns['reference_identity'](adapter)
            self.assertEqual(identity['provenance_status'],'unverified')
            with self.assertRaisesRegex(ValueError,'strategy'):
                ns['reference_identity'](adapter,require_provenance=True)
            meta={'student_model':ns['STUDENT_MODEL'],'label_format':'semantic','strategy':'label_first'}
            (adapter/'checkpoint_metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'strategy'):
                ns['reference_identity'](adapter,require_provenance=True)
            (adapter/'checkpoint_metadata.json').unlink()
            (root/'manifest.json').write_text(json.dumps({'student_model':ns['STUDENT_MODEL'],
                'label_format':'semantic','enhancement_manifest':{'strategy':'rationale'}}))
            identity=ns['reference_identity'](adapter,require_provenance=True)
            self.assertEqual(identity['provenance_status'],'verified_model_strategy_format')
            self.assertTrue(identity['metadata_source'].endswith('manifest.json'))

    def test_best_adapter_metadata_tracks_selected_epoch_not_last_epoch(self):
        ns,_,tok=load_helpers()
        notebook=json.loads((EXPERIMENTS/'SUDO_Student_Rationale_V4.ipynb').read_text())
        source='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
        node=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='ValidationCallback')
        ns.update(TrainerCallback=object,write_training_progress=lambda *a,**k:None,
            gpu_metrics=lambda:{'gpu_peak_allocated_gb':0.,'gpu_peak_reserved_gb':0.},
            prediction_samples=lambda *a:[],save_result_tables=lambda *a:None)
        ns['prepared']['val']=ns['prepared']['train'][:2]
        metric={'f1_macro_class':.7,'f1_micro':.7,'accuracy':.7,'pair_exact_match_accuracy':.5,'inference':{}}
        ns['inference_report']=lambda *a,**k:([r['gold'] for r in ns['prepared']['val']],metric,.4)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'ValidationCallback','exec'),ns)
        ns['SUDO_CONTEXT'].update(mix={'teacher_path':'teacher.jsonl','teacher_sha256':'teacher-sha'})
        class Model:
            def save_pretrained(self,path):
                path.mkdir(parents=True,exist_ok=True)
                (path/'adapter_model.safetensors').write_bytes(b'weights')
                (path/'adapter_config.json').write_text(json.dumps({'base_model_name_or_path':ns['STUDENT_MODEL']}))
            def train(self):pass
        tok.save_pretrained=lambda path:(path/'tokenizer_config.json').write_text('{}')
        with tempfile.TemporaryDirectory() as folder,patch.object(torch.cuda,'reset_peak_memory_stats'):
            path=Path(folder)/'adapter';callback=ns['ValidationCallback'](tok,path,'label')
            callback.experiment_key='run-hash'
            state=SimpleNamespace(epoch=1.,global_step=10,is_world_process_zero=True)
            callback.on_epoch_end(SimpleNamespace(),state,SimpleNamespace(),model=Model())
            best=json.loads((path/'checkpoint_metadata.json').read_text())
            self.assertEqual(best['epoch'],1.);self.assertEqual(best['global_step'],10)
            self.assertEqual(best['strategy'],'rationale');self.assertEqual(best['teacher_identity']['sha256'],'teacher-sha')
            self.assertEqual(best['selection']['kind'],'best')
            metric['f1_macro_class']=.6;state.epoch=2.;state.global_step=20
            callback.on_epoch_end(SimpleNamespace(),state,SimpleNamespace(),model=Model())
            self.assertEqual(json.loads((path/'checkpoint_metadata.json').read_text()),best)
            self.assertEqual(ns['reference_identity'](path,require_provenance=True)['provenance_status'],'verified_model_strategy_format')

    def test_epoch_checkpoint_keeps_shared_provenance_and_trainer_location(self):
        ns,_,tok=load_helpers('label_first')
        notebook=json.loads((EXPERIMENTS/'SUDO_Student_LabelFirst_V4.ipynb').read_text())
        source='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
        node=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='EpochCheckpointCallback')
        ns.update(TrainerCallback=object,write_training_progress=lambda *a,**k:None)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'EpochCheckpointCallback','exec'),ns)
        ns['SUDO_CONTEXT'].update(mix={'teacher_path':'teacher.jsonl','teacher_sha256':'teacher-sha'})
        tok.save_pretrained=lambda path:(path/'tokenizer_config.json').write_text('{}')
        validation=SimpleNamespace(history=[{'macro_class_f1':.7,'gold_label_ce':.4}],
            experiment_key='run-key',initialization={'base_model':ns['STUDENT_MODEL'],'adapter':None})
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            ns['OUTPUT_DIR']=folder;trainer_path=Path(folder)/'semantic/label_first/trainer'
            source_path=trainer_path/'checkpoint-10';source_path.mkdir(parents=True)
            (source_path/'optimizer.pt').write_bytes(b'test-state')
            state=SimpleNamespace(epoch=1.,global_step=10,is_world_process_zero=True)
            callback=ns['EpochCheckpointCallback'](tok,'label_first',validation)
            callback.on_save(SimpleNamespace(output_dir=str(trainer_path)),state,SimpleNamespace())
            self.assertFalse(source_path.exists());self.assertEqual(len(callback.checkpoints),1)
            meta=callback.checkpoints[0];saved=Path(meta['path'])
            self.assertEqual(saved.parent,Path(folder)/'checkpoints')
            self.assertTrue((saved/'optimizer.pt').exists())
            self.assertEqual(meta['strategy'],'label_first');self.assertEqual(meta['selection']['kind'],'epoch')
            self.assertEqual(meta['teacher_identity']['sha256'],'teacher-sha')
            self.assertEqual(meta['experiment_signature'],'run-key')

    def test_diagnostics_aggregate_examples_microbatches_and_rank_sums(self):
        ns,_,_=load_helpers('label_first',trainer_base=TrainerStub);ns['SUDO_CONTEXT']['alpha']=.7
        torch.manual_seed(123)
        logits=torch.randn(5,8,9)
        labels=torch.tensor([[-100,1,2,3,4,5,6,7]]*5)
        groups=torch.tensor([[0,1,1,1,1,1,1,2],[0,2,2,2,2,2,2,2],
                             [0,1,1,1,2,2,2,2],[0,1,1,1,1,1,1,2],[0,1,1,1,1,1,1,2]])
        keep=torch.ones_like(labels,dtype=torch.float);keep[1,4:6]=0
        tasks=torch.tensor([0,1,2,3,4]);scales=torch.tensor([1.,1.,1.,.1,.1]);combined=tasks==2
        full,parts=ns['enhanced_loss'](logits,labels,groups,keep,combined,scales,'label_first',True,.7,8.,1.,tasks)
        class Model(torch.nn.Module):
            def forward(self,input_ids,attention_mask):return SimpleNamespace(logits=logits[input_ids[:,0]])
        model=Model();trainer=ns['EnhancementTrainer']()
        def batch(indices):
            ix=torch.tensor(indices)
            return {'input_ids':ix[:,None].repeat(1,8),'attention_mask':torch.ones(len(ix),8,dtype=torch.long),
                    'labels':labels[ix],'group_ids':groups[ix],'keep_mask':keep[ix],
                    'task_scale':scales[ix],'task_id':tasks[ix],'is_combined':combined[ix]}
        for indices in ([0,1],[2],[3,4]):trainer.compute_loss(model,batch(indices))
        self.assertTrue(torch.allclose(trainer._diagnostic_window,parts['diagnostics'].double(),atol=1e-6))
        trainer.state.global_step=2;trainer.log({'loss':float(full)})
        logs=trainer.logged[-1]
        self.assertAlmostEqual(logs['objective'],float(full),places=6)
        self.assertEqual(logs['objective_examples'],5);self.assertEqual(logs['main_label_ce_examples'],2)
        self.assertEqual(logs['aux_ce_examples'],2);self.assertEqual(logs['bridge_loss_unscaled_examples'],1)
        self.assertAlmostEqual(sum(logs[k] for k in ('main_label_contribution','aux_contribution',
            'bridge_contribution','replay_contribution')),logs['objective'],places=6)
        # An unequal rank split must use global sum/count, not a mean of rank means.
        left=ns['enhanced_loss'](logits[:4],labels[:4],groups[:4],keep[:4],combined[:4],scales[:4],
                                'label_first',True,.7,8.,1.,tasks[:4])[1]['diagnostics'].double()
        right=ns['enhanced_loss'](logits[4:],labels[4:],groups[4:],keep[4:],combined[4:],scales[4:],
                                 'label_first',True,.7,8.,1.,tasks[4:])[1]['diagnostics'].double()
        trainer._diagnostic_window.copy_(left)
        with patch.object(torch.distributed,'is_initialized',return_value=True),patch.object(
                torch.distributed,'all_reduce',side_effect=lambda t,**kwargs:t.add_(right)) as reduce:
            trainer.state.global_step=3;trainer.log({'train_loss':float(full)})
        reduce.assert_called_once();self.assertAlmostEqual(trainer.logged[-1]['objective'],float(full),places=6)
        self.assertEqual(trainer._diagnostic_window.sum().item(),0.)
        model.eval()
        with torch.no_grad():trainer.compute_loss(model,batch([0]))
        self.assertEqual(trainer._diagnostic_window.sum().item(),0.)

    @unittest.skipUnless(os.environ.get('SUDO_TEST_DISTRIBUTED')=='1' and
        torch.distributed.is_available() and torch.distributed.is_gloo_available(),
        'Optional localhost Gloo integration: set SUDO_TEST_DISTRIBUTED=1 outside restricted network sandbox.')
    def test_diagnostics_real_two_process_cpu_reduce(self):
        import torch.multiprocessing as mp
        with tempfile.TemporaryDirectory() as folder:
            context=mp.spawn(distributed_diagnostic_worker,args=(folder,),nprocs=2,join=False)
            deadline=__import__('time').monotonic()+25
            while not context.join(timeout=1):
                if __import__('time').monotonic()>deadline:
                    for proc in context.processes:proc.terminate()
                    self.fail('Distributed diagnostics timed out.')
            logs=[json.loads((Path(folder)/f'rank{i}.json').read_text()) for i in (0,1)]
            self.assertEqual(logs[0],logs[1]);self.assertEqual(logs[0]['objective_examples'],3)
            self.assertEqual(logs[0]['objective'],5.)

    def test_exposure_and_paired_control_fingerprints(self):
        for strategy in ('rationale','label_first'):
            ns,sup,tok=load_helpers(strategy);ns['CURRICULUM']['enabled']=False
            ns['BRIDGE']={'mode':'evidence','pairs':3,'task_scale':.1}
            snapshots=[]
            with tempfile.TemporaryDirectory() as folder:
                ns['ROOT']=Path(folder)
                for arm in ('evidence','replay'):
                    ns['BRIDGE']['mode']=arm
                    with contextlib.redirect_stdout(io.StringIO()):
                        records,info=ns['build_training_records'](sup,tok)
                        payload=ns['prepare_enhancement_payload'](tok,records,info)
                    snapshots.append(json.loads(json.dumps(payload)))
                contexts=[p['context'] for p in snapshots]
                self.assertEqual(contexts[0]['paired_control']['fingerprint'],contexts[1]['paired_control']['fingerprint'])
                exposure=contexts[0]['exposure'];gold=17 if strategy=='label_first' else 13
                self.assertEqual(exposure['nominal']['gold_target_examples'],gold)
                self.assertEqual(exposure['nominal']['gold_aspect_targets'],gold*4)
                self.assertEqual(exposure['planned_run']['total_examples'],72)
                self.assertEqual(exposure['padding_count'],7)
                context=copy.deepcopy(contexts[1]);context['alpha']-=.1
                spec=ns['paired_control_spec'](snapshots[1]['records'],snapshots[1]['encoded'],context)
                self.assertNotEqual(spec['fingerprint'],contexts[0]['paired_control']['fingerprint'])


if __name__=='__main__':unittest.main()
