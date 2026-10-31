"""CPU checks for epoch checkpoint naming, state retention and DDP ownership."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest

NOTEBOOK=Path(__file__).resolve().parents[1]/'experiments'/'training' / 'SUDO_Student_Legacy.ipynb'


def load_callback(distributed=False,barriers=None):
    n=json.loads(NOTEBOOK.read_text())
    source='\n'.join(''.join(c['source']) for c in n['cells'] if c['cell_type']=='code')
    cls=next(x for x in ast.parse(source).body if isinstance(x,ast.ClassDef) and x.name=='EpochCheckpointCallback')
    def write_json(path,data):Path(path).write_text(json.dumps(data))
    ns={'TrainerCallback':object,'torch':SimpleNamespace(distributed=SimpleNamespace(
            is_initialized=lambda:distributed,barrier=lambda:barriers.append('barrier'))),
        'Path':Path,'re':re,'os':os,'STUDENT_MODEL':'Qwen/Qwen3-1.7B','ACTIVE_LABEL_FORMAT':'semantic',
        'OUTPUT_DIR':'/unused','QUANT_4BIT':True,'NUM_GPUS':2,'TRAIN':{'epochs':{'rationale':3}},'SEED':42,'DATA_HASH':'data',
        'write_json':write_json,'write_training_progress':lambda *a:None}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(NOTEBOOK),'exec'),ns)
    return ns


class CheckpointTests(unittest.TestCase):
    def test_each_epoch_keeps_adapter_and_complete_trainer_state_with_named_path(self):
        ns=load_callback()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);saved_tokenizers=[]
            ns['OUTPUT_DIR']=str(folder)
            trainer_dir=folder/'trainer';trainer_dir.mkdir()
            def save_tokenizer(path):
                saved_tokenizers.append(path);(Path(path)/'tokenizer_config.json').write_text('{}')
            cb=ns['EpochCheckpointCallback'](SimpleNamespace(save_pretrained=save_tokenizer),'rationale',
                 SimpleNamespace(history=[{'macro_class_f1':.6,'gold_label_ce':.2}]))
            control=object();args=SimpleNamespace(output_dir=str(trainer_dir))
            contents={'adapter_model.safetensors':b'adapter','adapter_config.json':b'{}',
                      'optimizer.pt':b'optimizer','scheduler.pt':b'scheduler','trainer_state.json':b'{}',
                      'rng_state_0.pth':b'rng0','rng_state_1.pth':b'rng1','scaler.pt':b'scaler'}
            for epoch,label_format in [(1,'semantic'),(2,'numeric')]:
                ns['ACTIVE_LABEL_FORMAT']=label_format
                native=trainer_dir/f'checkpoint-{epoch*10}';native.mkdir()
                for name,data in contents.items():(native/name).write_bytes(data)
                state=SimpleNamespace(global_step=epoch*10,epoch=float(epoch),is_world_process_zero=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertIs(cb.on_save(args,state,control),control)
                self.assertFalse(native.exists())
                checkpoint=Path(cb.checkpoints[-1]['path'])
                self.assertEqual(checkpoint.parent,folder/'checkpoints')
                self.assertRegex(checkpoint.name,rf'^Qwen3-1\.7B_{"sem" if label_format=="semantic" else "num"}_rat_e{epoch}_\d{{6}}-\d{{6}}Z$')
                for name,data in contents.items():self.assertEqual((checkpoint/name).read_bytes(),data)
                metadata=json.loads((checkpoint/'checkpoint_metadata.json').read_text())
                self.assertEqual(metadata['epoch'],epoch)
                self.assertEqual(metadata['student_model'],'Qwen/Qwen3-1.7B')
                self.assertEqual(metadata['label_format'],label_format)
                self.assertEqual(metadata['validation_macro_class_f1'],.6)
                self.assertTrue((checkpoint/'tokenizer_config.json').exists())
            self.assertEqual(len(list((folder/'checkpoints').glob('Qwen3-*'))),2)
            self.assertEqual(len(saved_tokenizers),2)

    def test_nonzero_ddp_rank_only_synchronizes(self):
        barriers=[];ns=load_callback(True,barriers)
        cb=ns['EpochCheckpointCallback'](None,'label_first',SimpleNamespace(history=[]))
        state=SimpleNamespace(global_step=10,epoch=1.,is_world_process_zero=False)
        control=object()
        self.assertIs(cb.on_save(SimpleNamespace(output_dir='/unused'),state,control),control)
        self.assertEqual(barriers,['barrier','barrier'])
        self.assertEqual(cb.checkpoints,[])

    def test_missing_native_checkpoint_is_reported(self):
        ns=load_callback()
        with tempfile.TemporaryDirectory() as folder:
            cb=ns['EpochCheckpointCallback'](None,'rationale',SimpleNamespace(history=[]))
            state=SimpleNamespace(global_step=10,epoch=1.,is_world_process_zero=True)
            with self.assertRaises(FileNotFoundError):cb.on_save(SimpleNamespace(output_dir=folder),state,None)


if __name__=='__main__':unittest.main()
