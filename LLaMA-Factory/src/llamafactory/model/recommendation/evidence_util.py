"""User-Evidence margin supervision. Counterfactual branch has no autograd graph."""
import time
import torch
from torch.nn import functional as F


def evidence_util_loss(positive_margins, negative_margins, valid, margin):
    if positive_margins.shape != negative_margins.shape or positive_margins.ndim != 2:
        raise ValueError('Util margins must be paired [batch, negatives] tensors')
    if valid.shape != positive_margins.shape[:1]:
        raise ValueError('Util valid mask must match rows')
    if not bool(valid.any()):
        return positive_margins.sum()*0.0
    return F.softplus(float(margin) - (positive_margins.float()[valid] - negative_margins.detach().float()[valid])).mean()


class EvidenceUtilMixin:
    enable_evidence_util_loss = False
    evidence_util_loss_weight = 0.005
    evidence_util_margin = 0.01

    def _should_pair_util(self, labels, kwargs):
        return (self.training and bool(getattr(self,'enable_evidence_util_loss',False))
                and labels is None and kwargs.get('compute_recommendation_loss',True)
                and kwargs.get('recommendation_query_positions') is not None
                and not kwargs.get('_evidence_util_child',False)
                and not kwargs.get('recommendation_ce_only',False))

    def _forward_util_pair(self, inputs):
        if not (getattr(self,'enable_graph_injection',False) and getattr(self,'enable_user_token_injection',False)):
            raise ValueError('Util training requires User Evidence injection')
        negatives=inputs.get('recommendation_negative_item_ids');donors=inputs.get('evidence_util_donors')
        if negatives is None or donors is None:
            raise ValueError('Util requires frozen shared negative IDs and User donor IDs')
        if inputs.get('past_key_values') is not None or inputs.get('inputs_embeds') is not None:
            raise ValueError('Util requires full token replay')
        if inputs.get('interleave_payload_override') is not None:
            raise ValueError('Util cannot combine with another payload intervention')
        positions=inputs['recommendation_query_positions'];device=inputs['input_ids'].device
        devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
        negative_inputs=dict(inputs,_evidence_util_child=True,compute_recommendation_loss=False,
            recommendation_query_positions=None,use_cache=False,return_dict=True,interleave_cache=None,
            evidence_corruption_seed=0,evidence_corruption_kind='user')
        start=time.perf_counter()
        # Never cache no-grad casts of trainable weights in the outer AMP context:
        # positive replay and checkpoint recomputation must retain their graph.
        with torch.random.fork_rng(devices=devices), torch.no_grad(), torch.autocast(
                device.type, enabled=torch.is_autocast_enabled(device.type),
                dtype=torch.get_autocast_dtype(device.type), cache_enabled=False):
            negative=self.forward(**negative_inputs)
            hidden=negative.last_hidden_state
            pos=positions.to(hidden.device);rows=torch.arange(len(pos),device=hidden.device)
            qhidden=hidden[rows,pos.clamp(0,hidden.shape[1]-1)]
            _,items=self._get_lightgcn_embeddings(self._get_graph_device(),allow_frozen_cache=True)
            q=F.normalize(self._project_query_features_for_ranking(qhidden.to(items.device),items.dtype),dim=-1)
            ids=negatives.to(items.device);targets=inputs['target_item_id'].to(items.device)
            positive=F.normalize(self._project_item_features_for_ranking(items[targets.clamp_min(0)],items.dtype),dim=-1)
            negative_items=F.normalize(self._project_item_features_for_ranking(items[ids.reshape(-1)],items.dtype).reshape(*ids.shape,-1),dim=-1)
            margins=(q*positive).sum(-1,keepdim=True)-(q[:,None]*negative_items).sum(-1)
            audit=negative.evidence_diagnostics
            valid=torch.tensor(audit['replaced_by_row'],device=items.device).gt(0)&pos.to(items.device).ge(0)&pos.to(items.device).lt(hidden.shape[1])&targets.ge(0)
        del negative,hidden,qhidden,q,positive,negative_items
        elapsed=time.perf_counter()-start
        positive_inputs=dict(inputs,_evidence_util_child=True,evidence_util_negative_margins=margins.detach(),evidence_util_pair_mask=valid)
        positive_inputs.pop('evidence_util_donors',None)
        result=self.forward(**positive_inputs)
        diagnostics=result.evidence_diagnostics or {}
        diagnostics.update(evidence_util_replaced_count=sum(audit['replaced_by_row']),
            evidence_util_branch_seconds=elapsed,evidence_util_branch_calls=1,corruption_records=audit['records'])
        result.evidence_diagnostics=diagnostics
        return result

    def _corrupt_evidence_payload(self,payload,record,lightgcn_item_embs,lightgcn_user_embs,target_user_ids,target_dtype,device,seed,state):
        donors=state.get('util_donors') if state is not None else None
        if donors is None:
            return super()._corrupt_evidence_payload(payload,record,lightgcn_item_embs,lightgcn_user_embs,target_user_ids,target_dtype,device,seed,state)
        if record.get('kind')!='user':return payload
        # A User Evidence occurrence can legitimately fall back to the learned
        # token when no neighbour candidates exist.  The epoch cache records
        # donors only for success_user occurrences and fills the missing
        # occurrence slots with -1; leave those payloads untouched instead of
        # failing the whole window.
        if record.get('status')!='success_user':return payload
        row=int(record['batch_idx']);occ=int(record['occurrence_idx'])
        if occ>=donors.shape[1]:return payload
        wrong=int(donors[row][occ])
        if wrong<0:return payload
        if not 0<=wrong<len(lightgcn_user_embs) or wrong==int(record['embedding_id']):
            raise ValueError('Invalid/unchanged Util donor')
        replacement=self._project_collab_features_for_llm(lightgcn_user_embs[wrong:wrong+1],target_dtype)
        state['replaced_by_row'][row]+=1
        state['records'].append(dict(batch_idx=row,kind='user',occurrence=occ,correct_user_id=int(record['embedding_id']),wrong_user_id=wrong))
        record.update(evidence_intervention='util_user_shuffle',correct_embedding_id=record['embedding_id'],embedding_id=wrong)
        return replacement.to(device=device,dtype=target_dtype)
