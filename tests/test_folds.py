from dataclasses import replace

import numpy as np
import pytest
from lsm_conference.records import EventSample
from lsm_conference.folds import group_folds, validate_groups


def samples():
    return [EventSample(str(k),str(k//2),'train',np.array([],dtype=np.int64),
                        np.array([],dtype=np.int64),1e-6,0,1.,k%2) for k in range(12)]


def test_group_safe_reproducible_folds():
    data=samples(); folds=group_folds(data,3,7)
    assert sorted(np.concatenate([v for _,v in folds]).tolist())==list(range(12))
    for a,b in folds:
        assert not ({data[i].group_id for i in a}&{data[i].group_id for i in b})
        assert {data[i].label for i in a}=={0,1}
    for (a,b),(c,d) in zip(folds,group_folds(data,3,7)):
        np.testing.assert_array_equal(a,c); np.testing.assert_array_equal(b,d)


def test_infeasible_class_groups_rejected():
    with pytest.raises(ValueError,match='fold'):
        group_folds(samples()[:2],3,7)


def test_group_cannot_cross_splits():
    first, second = samples()[:2]
    with pytest.raises(ValueError, match='group appears in multiple splits'):
        validate_groups([first, replace(second, split='validation')])


def test_duplicate_identity_rejected():
    first = samples()[0]
    with pytest.raises(ValueError, match='duplicate sample identity'):
        validate_groups([first, first])


def test_group_counting_does_not_rescan_every_sample_for_each_group():
    reads=[0]
    class Sample:
        def __init__(self,i):self.sample_id=str(i);self.label=i%2;self.split='train';self.group=str(i//2)
        @property
        def group_id(self):reads[0]+=1;return self.group
    data=[Sample(i) for i in range(200)]
    group_folds(data,2,7)
    assert reads[0]<12*len(data),'group histogram must use one indexed pass rather than quadratic record scans'
