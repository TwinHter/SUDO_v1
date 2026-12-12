"""Build standalone V3.4 from V3.1 with an external verified BGE top-3 index."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT/'distillation/experiments/training/student_v3'
PARENT = FOLDER/'SUDO_Student_Rationale_V3_1.ipynb'

def key(a,b):
    return hashlib.sha256(json.dumps([a,b],ensure_ascii=False).encode()).hexdigest()

def build():
    import pandas as pd
    splits={s:pd.read_csv(ROOT/f'data/sudo/data/reviews/beer-com-reviews_{f}.csv').to_dict('records')
            for s,f in [('train','train'),('val','validation'),('test','test')]}
    train=splits['train']; lookup={key(r['reviewText_1'],r['reviewText_2']):i for i,r in enumerate(train)}
    index={}; hashes={}; under=0
    for split in splits:
        p=ROOT/f'data/retrieval_context/{split}_rait_multi.json'
        hashes[split]=hashlib.sha256(p.read_bytes()).hexdigest()
        records=json.loads(p.read_text()); assert len(records)==len(splits[split])
        for q,rec in zip(splits[split],records):
            k=key(q['reviewText_1'],q['reviewText_2'])
            assert k==key(rec['review1_input'],rec['review2_input'])
            ids=[]
            for j in range(1,4):
                i=lookup[key(rec[f'review1_context_{j}'],rec[f'review2_context_{j}'])]
                demo=train[i]
                assert key(demo['reviewText_1'],demo['reviewText_2'])!=k
                assert demo['profileName']!=q['profileName']
                assert not ({demo['reviewText_1'],demo['reviewText_2']} & {q['reviewText_1'],q['reviewText_2']})
                if i not in ids: ids.append(i)
            assert ids
            under += len(ids)<2
            if k in index: assert index[k]==ids
            index[k]=ids
    payload={'index':index,'train_hashes':[key(r['reviewText_1'],r['reviewText_2']) for r in train],
             'retrieval_sha256':hashes,'retriever':'BAAI/bge-base-en-v1.5; max(min(S11,S22),min(S12,S21)); precomputed top3'}
    print('Queries with fewer than 2 distinct candidates:',under)
    index_path=Path(__file__).with_name('sudo-rag-v34-index.json')
    index_path.write_text(json.dumps(payload,ensure_ascii=False,separators=(',',':'))+'\n')
    packed=index_path.read_text()
    nb=json.loads(PARENT.read_text()); source=lambda i:''.join(nb['cells'][i]['source'])
    s=source(2).replace('STUDENT_VERSION = "3.1"','STUDENT_VERSION = "3.4"').replace('/kaggle/working/rat_v31_gpt0611_s17_k1660_w1','/kaggle/working/rat_v34_rag2_gpt0611_s17_k1660_w1')
    s=s.replace('# Rationale V3.1 —','# Rationale V3.4 RAG —').replace('"max_input_tokens": 2048','"max_input_tokens": 3072').replace('"max_train_tokens": 2560','"max_train_tokens": 3584')
    s=s.replace("remember_worker_cell('settings')", "N_FEWSHOT = 2  # 0..3; số demonstrations từ top-3 RAG có sẵn.\nRAG_INDEX_PATH = None  # Tự tìm sudo-rag-v34-index.json trong input Kaggle.\nremember_worker_cell('settings')")
    nb['cells'][2]['source']=s.splitlines(True)
    runtime=(Path(__file__).with_name('rag_v34.py').read_text())
    s=source(12).replace("STUDENT_REVIEW_REVISION='student-review-20261106'","STUDENT_REVIEW_REVISION='student-rag-v34-20261121-oomfix'")
    s=s.replace("def messages(system, user): return [{'role':'system','content':system},{'role':'user','content':user}]",'def messages(system, user): return rag_messages(system, user)')
    # Keep native FP16 on T4 rather than emulated BF16.
    if '(torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported())' not in s:
        s=s.replace('torch.cuda.is_bf16_supported()', '(torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported())')
    s=s.replace("'loss_policy':'fixed_pair_dual_task_ce_v31'", "'rag':rag_identity(),'loss_policy':'fixed_pair_dual_task_ce_v31'")
    s=s.replace("    model,tok=load_student(init_adapter,train=True)",
        "    if int(os.environ.get('RANK','0'))==0:\n"
        "        write_json(folder/'rag_manifest.json',{'identity':rag_identity(),'demonstrations':list(prepare_rag()['audit'].values())})\n"
        "    model,tok=load_student(init_adapter,train=True)")
    s=s.replace("    return metric\n",
        "    write_json(ROOT/name/'rag_manifest.json',{'identity':rag_identity(),'demonstrations':list(prepare_rag()['audit'].values())})\n"
        "    return metric\n", 1)
    s=s.replace("remember_worker_cell('student_functions')",runtime+"\nremember_worker_cell('student_functions')")
    nb['cells'][12]['source']=s.splitlines(True)
    s=source(16).replace("'metrics','student_functions']", "'metrics','student_functions','teacher_data']")
    nb['cells'][16]['source']=s.splitlines(True)
    nb['cells'][0]['source']=['# SUDO Student Rationale V3.4 — retrieval few-shot\n\n',
        'V3.1 fixed-pair objective + N_FEWSHOT=2 precomputed BGE train demonstrations. '
        'Labels task: demo reviews → Gold labels. Evidence task: demo reviews → validated Teacher evidence. '
        'Val/test: train demonstrations with labels only; no query Gold/evidence in input. '
        'Import, attach data-training + GPT0611 Teacher dataset, enable Internet/2T4, Run All. '
        'Attach sudo-rag-v34-index.json as an additional Kaggle Dataset; no retriever download. '
        'Full prompts are checked before training; no silent truncation.\n']
    nb['metadata'].update(sudo_notebook_version='3.4',sudo_experiment={'version':'3.4','parent':PARENT.name,
        'parent_sha256':hashlib.sha256(PARENT.read_bytes()).hexdigest(),'method':'retrieval_fewshot_rationale',
        'rag_payload_sha256':hashlib.sha256(packed.encode()).hexdigest(),'default_shots':2,
        'preset_reference':'GPT0611 Rationale V3.1.0 K1660 weight1, val0.697477/test0.693064; not a claimed global optimum'})
    for c in nb['cells']:
        if c['cell_type']=='code':
            c['execution_count']=None;c['outputs']=[];compile(''.join(c['source']),'v34','exec')
    out=FOLDER/'SUDO_Student_Rationale_V3_4.ipynb';out.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
    print(out)

if __name__=='__main__':build()
