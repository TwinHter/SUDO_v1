# Precomputed retrieval data; only train IDs, never held-out targets.
def rag_index_path():
    if RAG_INDEX_PATH is not None:
        path=Path(RAG_INDEX_PATH)
        if not path.is_file():raise FileNotFoundError(path)
        return path
    matches=sorted(Path('/kaggle/input').rglob('sudo-rag-v34-index.json'))
    if len(matches)!=1:
        raise ValueError('Attach exactly one dataset containing sudo-rag-v34-index.json, or set RAG_INDEX_PATH.')
    return matches[0]
_RAG_STATE = None

def rag_key(a,b):
    return hashlib.sha256(json.dumps([a,b],ensure_ascii=False).encode()).hexdigest()

def rag_identity():
    return {'policy':'bge_precomputed_top3_task_matched_v1','n_fewshot':N_FEWSHOT,
            'payload_sha256':hashlib.sha256(rag_index_path().read_bytes()).hexdigest(),
            'teacher_sha256':hashlib.sha256(Path(TEACHER_FULL_PATH).read_bytes()).hexdigest()}

def prepare_rag():
    global _RAG_STATE
    if _RAG_STATE is not None:return _RAG_STATE
    if type(N_FEWSHOT) is not int or not 0<=N_FEWSHOT<=3:
        raise ValueError('N_FEWSHOT must be 0..3: existing RAG contains top3 candidates/query.')
    payload=json.loads(rag_index_path().read_text())
    train=prepared['train']
    if [rag_key(r['reviewText_1'],r['reviewText_2']) for r in train]!=payload['train_hashes']:
        raise ValueError('Gold train pool/order changed from embedded retrieval provenance.')
    teacher=import_full_rationales() if N_FEWSHOT else {}
    selected_high=set((globals().get('FIXED_BUDGET_CONTEXT') or {}).get('selected_high_ids')
                      or [i for i,item in teacher.items() if item.get('priority')=='high'])
    queries={}
    for split,rows in prepared.items():
        for r in rows:
            k=rag_key(r['reviewText_1'],r['reviewText_2'])
            if k not in payload['index']:raise ValueError('Query reviews not found in verified RAG index.')
            for u,t in [(label_user(r),'label'),(rationale_user(r,ASPECTS),'evidence')]:
                entry=queries.setdefault(u,{'hash':k,'task':t,'targets':[]})
                if (split,r['id']) not in entry['targets']:
                    entry['targets'].append((split,r['id']))
    _RAG_STATE={'payload':payload,'train':train,'teacher':teacher,'high_pool':selected_high,'queries':queries,'audit':{}}
    return _RAG_STATE

def rag_messages(system,user):
    if N_FEWSHOT==0:return [{'role':'system','content':system},{'role':'user','content':user}]
    state=prepare_rag()
    if user not in state['queries']:raise ValueError('Unknown query template; cannot safely attach RAG demos.')
    q=state['queries'][user]
    k,task=q['hash'],q['task']
    if system != (LABEL_SYSTEM if task=='label' else RATIONALE_SYSTEM):
        raise ValueError('RAG task/system mismatch.')
    candidates=state['payload']['index'][k]
    chosen=[i for i in candidates if task=='label' or (i in state['teacher'] and i in state['high_pool'])][:N_FEWSHOT]
    if not chosen and task=='evidence':
        chosen=[i for i in candidates if i in state['teacher']][:N_FEWSHOT]
    # Never use invalid Teacher evidence or replace with held-out/own-query evidence.
    if not chosen:raise ValueError(f'RAG query {k}: no valid {task} demonstration.')
    result=[{'role':'system','content':system}]
    for i in chosen:
        row=state['train'][i]
        if rag_key(row['reviewText_1'],row['reviewText_2'])==k:raise ValueError('Self retrieval blocked.')
        _,demo_user,target=(label_example(row) if task=='label' else
                           rationale_example(row,state['teacher'][i]['supervision']))
        result.extend([{'role':'user','content':demo_user},{'role':'assistant','content':target}])
    result.append({'role':'user','content':user})
    for split,row_id in q['targets']:
        state['audit'][f'{split}:{row_id}:{task}']={
            'split':split,'query_id':row_id,'query_review_hash':k,'task':task,'train_demo_ids':chosen}
    return result
