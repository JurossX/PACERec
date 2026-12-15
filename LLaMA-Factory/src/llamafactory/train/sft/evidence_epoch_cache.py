"""Epoch-frozen negatives and label-blind User Evidence donors from actual replay."""
import hashlib
import json
import math
from pathlib import Path
import time
from types import MethodType
import numpy as np
import torch
import torch.distributed as dist
from .trajectory_store import atomic_json, digest, identity_hash, read_batches


def sample_negative_ids(catalog, positives, target, hard_ids, *, seed, sample_index, epoch, count=15, hard_count=7):
    eligible=sorted(set(map(int,catalog))-set(map(int,positives))-{int(target)})
    if len(eligible)<count:raise ValueError('Fewer than15 distinct legal negative items')
    generator=np.random.default_rng(np.random.SeedSequence([int(seed),int(epoch),int(sample_index),1907]))
    legal=set(eligible);hard=list(dict.fromkeys(int(x) for x in hard_ids if int(x) in legal))
    n=min(hard_count,len(hard));picked=generator.choice(hard,n,replace=False).tolist() if n else []
    remaining=sorted(legal-set(picked));picked+=generator.choice(remaining,count-n,replace=False).tolist()
    return picked,n


def donor_permutation(entries,seed):
    if not entries:return []
    rng=np.random.default_rng(seed);n=len(entries)
    def valid(i,j):return entries[i]['user_id']!=entries[j]['user_id'] and entries[i]['embedding_id']!=entries[j]['embedding_id']
    for _ in range(20):
        perm=rng.permutation(n)
        for i in range(n):
            if valid(i,int(perm[i])):continue
            for j in rng.permutation(n):
                if i!=j and valid(i,int(perm[j])) and valid(int(j),int(perm[i])):
                    perm[i],perm[j]=perm[j],perm[i];break
            else:break
        if all(valid(i,int(j)) for i,j in enumerate(perm)):
            return [dict(e,donor_embedding_id=entries[int(perm[i])]['embedding_id'],donor_sample_index=entries[int(perm[i])]['sample_index']) for i,e in enumerate(entries)]
    raise ValueError('Cannot construct cross-user, different-ID Evidence permutation')


def model_digest(model):
    sha=hashlib.sha256()
    for name,value in model.named_parameters():
        if value.requires_grad:
            sha.update(name.encode());sha.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


def needed(trainer):
    return (getattr(trainer.finetuning_args,'enable_evidence_util_loss',False)
            or trainer.finetuning_args.recommendation_negative_sampling=='mixed_hard')


def ensure_epoch_cache(trainer, model):
    if not needed(trainer):return
    epoch=int(math.floor(float(trainer.state.epoch or 0)))
    if getattr(trainer,'_evidence_cache_epoch',None)==epoch:return
    store=getattr(trainer,'_trajectory_store',None)
    if store is None:raise ValueError('Evidence ranking requires bound immutable token trajectories')
    fine=trainer.finetuning_args;rank=trainer.accelerator.process_index;world=trainer.accelerator.num_processes
    folder=Path(trainer.args.output_dir)/'evidence_epoch_cache'/f'epoch_{epoch+1:03d}'
    folder.mkdir(parents=True,exist_ok=True);manifest=folder/'manifest.json'
    contract=dict(epoch=epoch,seed=int(trainer.args.seed),trajectory_sha256=store.manifest_sha256,
                  world_size=world,mixed_hard=fine.recommendation_negative_sampling=='mixed_hard',
                  util=bool(getattr(fine,'enable_evidence_util_loss',False)),count=int(fine.bpr_num_negatives),
                  hard_topk=int(getattr(fine,'hard_negative_topk',100)),hard_count=int(getattr(fine,'hard_negative_count',7)),
                  validation_sample_limit=getattr(trainer,'_evidence_cache_sample_limit',None))
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved['contract']!=contract:raise ValueError('Epoch sampling contract changed')
        if digest(folder/'samples.json')!=saved['samples_sha256']:raise ValueError('Epoch negative/donor cache corruption')
    else:
        # A mid-epoch restart must never remine with an already-updated model.
        if float(trainer.state.epoch or 0)-epoch>1e-8:raise ValueError('Missing epoch cache during mid-epoch resume')
        host=trainer._get_ranking_host_model();unwrapped=trainer.accelerator.unwrap_model(model)
        snapshot=model_digest(unwrapped);all_rows=[]
        for shard in store.manifest['shards']:
            for _,batch in read_batches(store.directory/shard):all_rows.extend(batch['rows'])
        all_rows.sort(key=lambda r:r['sample_index'])
        if contract['validation_sample_limit'] is not None:all_rows=all_rows[:contract['validation_sample_limit']]
        rows=all_rows[rank::world]
        output=[];actual=[];original=host._build_interleave_payload_for_occurrence;current=[]
        def record(this,*args,**kwargs):
            value,audit=original(*args,**kwargs)
            if audit.get('kind')=='user' and audit.get('status')=='success_user':
                local=int(audit['batch_idx']);sample=current[local]
                actual.append(dict(sample_index=sample['sample_index'],user_id=sample['user_id'],
                                   occurrence=int(audit['occurrence_idx']),embedding_id=int(audit['embedding_id'])))
            return value,audit
        host._build_interleave_payload_for_occurrence=MethodType(record,host)
        was_training=unwrapped.training;start=time.perf_counter();device=trainer.accelerator.device
        batch_size=int(trainer.args.per_device_train_batch_size)
        try:
            unwrapped.eval()
            with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []),torch.no_grad():
                for start_idx in range(0,len(rows),batch_size):
                    current=rows[start_idx:start_idx+batch_size];width=max(len(r['payload']['input_ids']) for r in current)
                    ids=torch.full((len(current),width),trainer.processing_class.pad_token_id or 0,dtype=torch.long,device=device)
                    mask=torch.zeros_like(ids);positions=[];starts=[]
                    for i,row in enumerate(current):
                        payload=row['payload'];seq=payload['input_ids'];ids[i,:len(seq)]=torch.tensor(seq,device=device)
                        mask[i,:len(seq)]=1;align=trainer._get_align_pad_token_id()
                        if align is not None:mask[i].masked_fill_(ids[i]==align,0)
                        if payload['failure_reason'] is not None:raise ValueError('Mining requires a valid cached query for every training sample')
                        positions.append(payload['query_position']);starts.append(payload['interleave_response_start_position'])
                    with trainer.compute_loss_context_manager(),trainer._generated_replay_generation_context(host):
                        result=unwrapped(input_ids=ids,attention_mask=mask,user_id=torch.tensor([r['user_id'] for r in current],device=device),
                            interleave_response_start_positions=torch.tensor(starts,device=device),strict_interleave_response_alignment=True,
                            compute_recommendation_loss=False,use_cache=False,return_dict=True,logits_to_keep=1)
                        hidden=result.last_hidden_state[torch.arange(len(current),device=device),torch.tensor(positions,device=device)]
                        query=torch.nn.functional.normalize(host._project_query_features_for_ranking(hidden,host.lm_head.weight.dtype),dim=-1)
                        table,valid=host._get_full_recommendation_item_embedding_table(query.device,query.dtype)
                        scores=(query.to(table)@table.T).float().cpu().numpy()
                    for i,row in enumerate(current):
                        positive=host.user_positive_items.get(int(row['user_id']),set());target=row['target_item_id']
                        catalog=[int(x) for x in host.all_catalog_item_ids if int(x) not in positive and int(x)!=target]
                        hard=sorted(catalog,key=lambda j:(-float(scores[i,j]),j))[:contract['hard_topk']] if contract['mixed_hard'] else []
                        if contract['mixed_hard']:
                            negatives,n=sample_negative_ids(host.all_catalog_item_ids,positive,target,hard,seed=contract['seed'],sample_index=row['sample_index'],epoch=epoch,count=contract['count'],hard_count=contract['hard_count'])
                        else:
                            negatives=host._sample_negative_item_ids([row['user_id']],[target],num_negatives=contract['count'],sample_indices=[row['sample_index']],chunk_indices=[0],epoch=epoch,seed=contract['seed'],chunk_size=contract['count'])[0]
                            n=0
                        output.append(dict(sample_index=row['sample_index'],user_id=row['user_id'],target_item_id=target,
                                           negative_item_ids=negatives,hard_candidate_ids=hard,hard_count=n))
                    del result,hidden,query
                    if start_idx%400==0:print(f'EVIDENCE_MINING epoch={epoch+1} rank={rank} {start_idx}/{len(rows)}',flush=True)
        finally:
            host._build_interleave_payload_for_occurrence=original;unwrapped.train(was_training)
        atomic_json(folder/f'rank{rank}.json',dict(snapshot_sha256=snapshot,rows=output,evidence=actual,seconds=time.perf_counter()-start))
        if dist.is_initialized():dist.barrier()
        if rank==0:
            shards=[json.loads((folder/f'rank{i}.json').read_text()) for i in range(world)]
            if len({x['snapshot_sha256'] for x in shards})!=1:raise ValueError('DDP model snapshots differ before mining')
            samples=sorted([r for s in shards for r in s['rows']],key=lambda r:r['sample_index'])
            if [x['sample_index'] for x in samples]!=list(range(len(all_rows))):raise ValueError('Incomplete mining coverage')
            evidence=sorted([r for s in shards for r in s['evidence']],key=lambda r:(r['sample_index'],r['occurrence']))
            donor=donor_permutation(evidence,np.random.SeedSequence([contract['seed'],epoch,9929])) if contract['util'] else []
            for row in samples:row['user_donors']={}
            for e in donor:
                dest=samples[e['sample_index']]['user_donors']
                # Some User Evidence occurrences legitimately fall back to the
                # learned token when no neighbor candidates exist. Keep the
                # donor map sparse by occurrence; the replay loss consumes it
                # by occurrence index and must not renumber later payloads.
                dest[str(e['occurrence'])]=e['donor_embedding_id']
            atomic_json(folder/'samples.json',samples)
            atomic_json(folder/'actual_evidence.json',evidence);atomic_json(folder/'donors.json',donor)
            atomic_json(manifest,dict(contract=contract,snapshot_sha256=snapshot,samples_sha256=digest(folder/'samples.json'),
                                     seconds=max(x['seconds'] for x in shards),count=len(samples),donor_count=len(donor)))
        if dist.is_initialized():dist.barrier()
    trainer._evidence_epoch_samples=json.loads((folder/'samples.json').read_text())
    trainer._evidence_cache_epoch=epoch
    print(f'EVIDENCE_CACHE_READY epoch={epoch+1} rank={rank} {manifest}',flush=True)


def attach_epoch_cache(trainer, common_inputs):
    if not needed(trainer):return
    if not hasattr(trainer,'_evidence_epoch_samples'):raise RuntimeError('Epoch cache must be initialized before replay')
    indices=common_inputs.get('bpr_negative_sample_index')
    if indices is None:raise ValueError('Missing stable sample index for shared ranking negatives')
    entries=[trainer._evidence_epoch_samples[int(i)] for i in indices.detach().cpu().tolist()]
    users=common_inputs['user_id'].detach().cpu().tolist();targets=common_inputs['target_item_id'].detach().cpu().tolist()
    if any(e['user_id']!=u or e['target_item_id']!=t for e,u,t in zip(entries,users,targets)):raise ValueError('Sampling cache sample identity changed')
    device=common_inputs['user_id'].device
    common_inputs['recommendation_negative_item_ids']=torch.tensor([e['negative_item_ids'] for e in entries],device=device)
    if getattr(trainer.finetuning_args,'enable_evidence_util_loss',False):
        width=max(1,max((max(map(int,e['user_donors']))+1) if e['user_donors'] else 0 for e in entries))
        common_inputs['evidence_util_donors']=torch.tensor([[e['user_donors'].get(str(i),-1) for i in range(width)] for e in entries],device=device)
