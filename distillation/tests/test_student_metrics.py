"""CPU checks for baseline-compatible three-class metrics and reports."""
import ast
from collections import defaultdict
import contextlib
import io
import json
import os
from pathlib import Path
import random
import re
import tempfile
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

NOTEBOOK = Path(__file__).resolve().parents[1]/'experiments'/'training' / 'SUDO_Student_Legacy.ipynb'


def load_reporting():
    n=json.loads(NOTEBOOK.read_text())
    code='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
    names={'parse_labels','prf','score_predictions','metric_tables','class_count_table','runtime_table','notebook_reporting',
           'result_html','show_result','save_result_tables','prediction_samples','write_training_progress','run_training'}
    tree=ast.parse(code)
    nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names or
           isinstance(x,ast.ClassDef) and x.name=='ValidationCallback']
    ns={'defaultdict':defaultdict,'np':np,'pd':pd,'os':os,'Path':Path,'json':json,'random':random,
        'CLASSES':[1,-1,0],'ASPECTS':['appearance','aroma','palate','taste'],
        'ACTIVE_LABEL_FORMAT':'semantic','SEM_TO_NUM':{'R1':1,'R2':-1,'SAME':0,'MISSING':None},
        'LABEL_PATTERN':re.compile(r'(appearance|aroma|palate|taste)\s*(?:=|:|\s)\s*(R1|R2|SAME|MISSING)(?=\s|$)',re.I),
        'render_label':lambda c:{1:'R1',-1:'R2',0:'SAME',None:'MISSING'}[c],
        'OUTPUT_DIR':'/unused','TrainerCallback':object,'SEED':42,'EVAL':{'print_samples':2},
        'LABEL_FIRST_SYSTEM':'first','LABEL_SYSTEM':'label',
        'label_first_user':lambda row:row['gold'],'label_user':lambda row:row['gold'],
        'chat_prompt':lambda tok,system,user:system+' '+user}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(NOTEBOOK),'exec'),ns)
    return ns


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.ns=load_reporting()
        self.gold='appearance=R1 aroma=R2 palate=SAME taste=MISSING'
        self.rows=[{'id':i,'gold':self.gold} for i in range(3)]
        self.pred=[self.gold.replace('taste=MISSING','taste=R1'),self.gold,'bad prediction']
        self.metric=self.ns['score_predictions'](self.rows,self.pred)
        self.metric['inference']={'prediction_seconds':6.,'pairs_per_second':.5,'prediction_count':3,
            'gold_ce_seconds':1.,'gpu_peak_allocated_gb':2.,'gpu_peak_reserved_gb':3.,'cpu_rss_gb':4.}

    def test_accuracy_and_pair_exact_match_are_distinct(self):
        self.assertAlmostEqual(self.metric['accuracy'],6/9)
        self.assertAlmostEqual(self.metric['pair_exact_match_accuracy'],1/3)
        self.assertEqual(self.metric['support'],9)
        self.assertEqual(self.metric['gold_non_missing_count'],9)
        self.assertEqual(self.metric['excluded_missing_match_count'],2)
        self.assertEqual(self.metric['gold_missing_predicted_class_count'],1)
        self.assertAlmostEqual(self.metric['accuracy_including_missing'],7/12)
        self.assertEqual(self.metric['invalid_count'],1)
        self.assertEqual(self.metric['invalid_label_count'],4)

    def test_per_aspect_scores_include_accuracy_and_all_prf(self):
        for aspect,expected in [('appearance',2/3),('aroma',2/3),('palate',2/3),('taste',0.)]:
            m=self.metric['per_aspect'][aspect]
            self.assertAlmostEqual(m['accuracy'],expected)
            for key in ['precision_micro','recall_micro','f1_micro','precision_macro_class','recall_macro_class','f1_macro_class']:
                self.assertIn(key,m)
        self.assertEqual(self.metric['per_aspect']['taste']['support'],0)
        self.assertEqual(self.metric['per_aspect']['taste']['gold_non_missing_count'],0)
        self.assertEqual(self.metric['per_aspect']['taste']['excluded_missing_match_count'],2)

    def test_invalid_prediction_counts_as_wrong(self):
        m=self.ns['prf']([1,-1,0,None],[1,-1,1,'INVALID'])
        self.assertAlmostEqual(m['f1_micro'],2/3)
        self.assertAlmostEqual(m['precision_macro_class'],.5)
        self.assertAlmostEqual(m['f1_macro_class'],5/9)
        self.assertEqual(m['invalid_label_count'],1)

    def test_missing_matches_are_excluded_from_metrics(self):
        m=self.ns['prf']([None,None],[None,None])
        self.assertEqual(m['accuracy'],0.)
        self.assertEqual(m['support'],0)
        self.assertEqual(m['excluded_missing_match_count'],2)
        self.assertEqual(m['f1_macro_class'],0.)

    def test_missing_is_not_a_class_but_confusion_with_it_is_penalized(self):
        false_negative=self.ns['prf']([1],[None])
        false_positive=self.ns['prf']([None],[1])
        self.assertEqual(false_negative['recall_micro'],0.)
        self.assertEqual(false_negative['false_negative_count'],1)
        self.assertEqual(false_positive['precision_micro'],0.)
        self.assertEqual(false_positive['false_positive_count'],1)

    def test_per_class_exposes_complete_one_vs_rest_confusion_counts(self):
        m=self.ns['prf']([1,-1,0,None],[1,-1,1,None])
        by_label={x['label']:x for x in m['per_class']}
        self.assertEqual(
            {k:by_label['R1'][k] for k in ['tp','fp','fn','tn']},
            {'tp':1,'fp':1,'fn':0,'tn':2},
        )
        self.assertEqual(
            {k:by_label['R2'][k] for k in ['tp','fp','fn','tn']},
            {'tp':1,'fp':0,'fn':0,'tn':3},
        )
        self.assertAlmostEqual(by_label['R1']['accuracy_ovr'],3/4)
        self.assertEqual(sum(by_label['R1'][k] for k in ['tp','fp','fn','tn']),4)

    def test_macro_aspect_is_mean_of_aspect_macro_class(self):
        expected=sum(m['f1_macro_class'] for m in self.metric['per_aspect'].values())/4
        self.assertAlmostEqual(self.metric['f1_macro_aspect'],expected)

    def test_prediction_count_mismatch_is_rejected(self):
        with self.assertRaises(AssertionError):self.ns['score_predictions'](self.rows,self.pred[:2])

    def test_tables_export_all_five_scopes(self):
        scores,averages=self.ns['metric_tables'](self.metric)
        self.assertEqual(list(scores['scope']),['Overall','appearance','aroma','palate','taste'])
        self.assertEqual(len(averages),4)
        counts=self.ns['class_count_table'](self.metric)
        self.assertEqual(len(counts),15)
        self.assertTrue({'tp','fp','fn','tn','accuracy_ovr'}.issubset(counts.columns))
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder)/'test_report'
            sample={'id':1,'prompt':'<script>review</script>','prediction':self.gold,'gold':self.gold}
            self.ns['save_result_tables'](base,'TEST',self.metric,.2,[sample])
            html=base.with_suffix('.html').read_text()
            self.assertIn('&lt;script&gt;',html);self.assertNotIn('<script>',html)
            data=pd.read_csv(str(base)+'_scores.csv')
            self.assertEqual(len(data),5)
            self.assertIn('accuracy',data.columns)
            class_data=pd.read_csv(str(base)+'_class_counts.csv')
            self.assertEqual(len(class_data),15)

    def test_runtime_table_labels_wall_time_per_pair(self):
        table=self.ns['runtime_table'](self.metric['inference'])
        row=table[table['metric']=='Prediction wall time / pair'].iloc[0]
        self.assertEqual(row['value'],2000.)

    def test_legacy_metrics_keep_macro_values_without_inventing_accuracy(self):
        old={'micro_precision':.6,'micro_recall':.6,'micro_f1':.6,
             'macro_class_precision':.5,'macro_class_recall':.4,'macro_class_f1':.45,
             'macro_aspect_f1':.44,'per_aspect':{'taste':{'micro_precision':.7,'macro_precision':.6,'macro_f1':.55}}}
        scores,averages=self.ns['metric_tables'](old)
        self.assertIsNone(scores.iloc[0]['accuracy'])
        self.assertEqual(scores.iloc[1]['precision_macro_class'],.6)
        self.assertEqual(averages[averages['average']=='Macro aspect'].iloc[0]['f1'],.44)

    def test_validation_saves_epoch_report_and_best_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            args=SimpleNamespace(output_dir=str(Path(folder)/'trainer'))
            state=SimpleNamespace(global_step=10,max_steps=20,epoch=1.,is_world_process_zero=True)
            def write_json(path,data):
                path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))
            class Model:
                def save_pretrained(self,path):Path(path).mkdir(parents=True,exist_ok=True)
                def train(self):pass
            self.ns.update({'torch':SimpleNamespace(distributed=SimpleNamespace(is_initialized=lambda:False),
                            cuda=SimpleNamespace(reset_peak_memory_stats=lambda:None)),
                'gpu_metrics':lambda:{'gpu_peak_allocated_gb':3.,'gpu_peak_reserved_gb':5.},
                'write_json':write_json,'prepared':{'val':self.rows},
                'inference_report':lambda *a,**k:(self.pred,self.metric,.2)})
            callback=self.ns['ValidationCallback'](None,Path(folder)/'adapter','label')
            with contextlib.redirect_stdout(io.StringIO()):
                callback.on_epoch_end(args,state,None,model=Model())
            report=json.loads((Path(folder)/'validation_epoch_1.json').read_text())
            self.assertIn('per_aspect',report['metrics'])
            self.assertIn('accuracy',report['metrics'])
            self.assertTrue((Path(folder)/'validation_epoch_1.html').exists())
            self.assertTrue((Path(folder)/'adapter').is_dir())
            self.assertEqual(callback.train_peak_allocated_gb,3.)

    def test_parent_runner_displays_epoch_report_and_keeps_noise_in_log(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            script=root/'fake_worker.py'
            script.write_text('''import json,os,sys
from pathlib import Path
spec=Path(sys.argv[2]);folder=spec.parent
run_id=os.environ['SUDO_RUN_ID']
print('SETUP_NOISE ' * 10000,flush=True)
(folder/'training_progress.json').write_text(json.dumps({'run_id':run_id,'steps':2,'total':2,'epoch':1.,'stage':'done'}))
report={'run_id':run_id,'epoch':1.,'metrics':{'accuracy':.75},'gold_label_ce':.2,'samples':[]}
(folder/'validation_epoch_1.json').write_text(json.dumps(report))
(folder/'adapter').mkdir(exist_ok=True)
(folder/'adapter'/'adapter_config.json').write_text('{}')
(folder/'manifest.json').write_text(json.dumps({'validation_history':[],'best_validation_f1':.7,'train_runtime_seconds':1.,'train_loss':.3,'effective_batch_size':8}))
''')
            shown=[]
            class Bar:
                def __init__(self,**kwargs):self.total=None;self.n=0
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def update(self,n):self.n+=n
                def refresh(self):pass
                def set_postfix(self,*args,**kwargs):pass
            def write_json(path,data):Path(path).write_text(json.dumps(data))
            self.ns.update({'ROOT':root,'OUTPUT_DIR':str(root),'NUM_GPUS':1,'STUDENT_MODEL':'fake','sys':sys,'subprocess':__import__('subprocess'),
                'make_student_worker_script':lambda:script,'write_json':write_json,
                'AutoTokenizer':SimpleNamespace(from_pretrained=lambda *a:None),
                'print_examples':lambda *a:None,'tqdm':Bar,
                'show_result':lambda *args:shown.append(args)})
            console=io.StringIO()
            with contextlib.redirect_stdout(console):
                adapter=self.ns['run_training']('rationale',[])
            self.assertEqual(adapter,root/'rationale'/'adapter')
            self.assertEqual(len(shown),1)
            self.assertEqual(shown[0][1]['accuracy'],.75)
            self.assertNotIn('SETUP_NOISE',console.getvalue())
            self.assertIn('SETUP_NOISE',(root/'rationale'/'train.log').read_text())


if __name__=='__main__':unittest.main()
