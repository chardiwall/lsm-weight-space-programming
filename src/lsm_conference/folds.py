"""Deterministic group-preserving folds, refusing unsupported class coverage."""
import numpy as np
from .records import EventSample


def validate_groups(samples: list[EventSample]) -> None:
    identities, groups = set(), {}
    for sample in samples:
        if sample.sample_id in identities:
            raise ValueError('duplicate sample identity')
        identities.add(sample.sample_id)
        if groups.setdefault(sample.group_id, sample.split) != sample.split:
            raise ValueError('group appears in multiple splits')


def group_folds(samples:list[EventSample],n_folds:int,seed:int)->list[tuple[np.ndarray,np.ndarray]]:
    validate_groups(samples)
    if n_folds<2 or any(s.split!='train' for s in samples):
        raise ValueError('folds require training samples and at least two folds')
    labels=sorted({s.label for s in samples}); groups=sorted({s.group_id for s in samples})
    if len(groups)<n_folds or len(labels)<2:
        raise ValueError('infeasible fold group/class counts')
    group_index={g:i for i,g in enumerate(groups)};class_index={c:i for i,c in enumerate(labels)}
    table=np.zeros((len(groups),len(labels)),dtype=int)
    for sample in samples:table[group_index[sample.group_id],class_index[sample.label]]+=1
    if np.any((table>0).sum(0)<n_folds):
        raise ValueError('class lacks enough independent groups for folds')
    rng=np.random.default_rng(seed); order=rng.permutation(len(groups))
    order=sorted(order,key=lambda i:-np.max(table[i]/table.sum(0)))
    totals=np.zeros((n_folds,len(labels))); assignment={}
    for k,i in enumerate(order):
        if k<n_folds:
            f=k
        else:
            scores=[]
            for j in range(n_folds):
                trial=totals.copy(); trial[j]+=table[i]
                scores.append(np.sum((trial/table.sum(0))**2))
            f=int(np.argmin(scores))
        assignment[groups[i]]=f; totals[f]+=table[i]
    result=[]
    for f in range(n_folds):
        va=np.array([i for i,s in enumerate(samples) if assignment[s.group_id]==f],dtype=int)
        tr=np.array([i for i,s in enumerate(samples) if assignment[s.group_id]!=f],dtype=int)
        if {samples[i].label for i in va}!=set(labels) or {samples[i].label for i in tr}!=set(labels):
            raise ValueError('group allocation cannot support requested fold class coverage')
        result.append((tr,va))
    return result
