"""The common evaluation must not reward extra representation nodes."""
import numpy as np
from scipy.interpolate import BSpline
from metrics.common_vessel_metrics import evaluate_common_vessels,aggregate_common_vessels


def reference(path,points):
    np.savez(path,nodes=points[[0,-1]],edges=[[0,1]],metric=np.eye(3),full_paths=points,path_offsets=[0,len(points)])


def test_degree_two_subdivision_preserves_common_scores(tmp_path):
    path=tmp_path/'guide.npz';nodes=np.array([[0.,0,0],[1.,0,0]])
    reference(path,nodes)
    a=evaluate_common_vessels({'nodes':nodes,'edges':[[0,1]]},path)
    b=evaluate_common_vessels({'nodes':[[0,0,0],[.5,0,0],[1,0,0]],'edges':[[0,1],[1,2]]},path)
    for key in a:
        if key.startswith('common_'):assert np.allclose(a[key],b[key]),key
    assert a['native_predicted_nodes']==2 and b['native_predicted_nodes']==3
    assert aggregate_common_vessels([{'sample_id':'fixture',**b}])['common_anchor_f1']==1


def test_curvature_is_scored_against_full_guide(tmp_path):
    path=tmp_path/'guide.npz';controls=np.array([[0.,0,0],[.2,2.5,0],[.8,2.5,0],[1.,0,0]])
    curve=BSpline([0,0,0,0,1,1,1,1],controls,3)(np.linspace(0,1,257));reference(path,curve)
    straight=evaluate_common_vessels({'nodes':curve[[0,-1]],'edges':[[0,1]]},path)
    curved=evaluate_common_vessels({'nodes':curve[[0,-1]],'edges':[[0,1]],'spline_controls':[controls]},path)
    assert straight['common_branch_tp']==curved['common_branch_tp']==1
    assert curved['common_guide_distance_mm']<1e-10
    assert straight['common_guide_distance_mm']>curved['common_guide_distance_mm']
    assert aggregate_common_vessels([curved])['common_curve_f1']==1
    assert aggregate_common_vessels([straight])['common_curve_f1']<1


def test_missing_vessel_is_counted_in_global_geometry(tmp_path):
    path=tmp_path/'guide.npz';reference(path,np.array([[0.,0,0],[1.,0,0]]))
    row=evaluate_common_vessels({'nodes':[],'edges':[]},path)
    summary=aggregate_common_vessels([row])
    assert summary['common_branch_coverage']==0
    assert summary['common_curve_recall']==0 and summary['common_curve_f1']==0


def graph_cache(path,nodes,edges):
    nodes=np.asarray(nodes,float);edges=np.asarray(edges,int).reshape(-1,2);curves=[nodes[e] for e in edges]
    np.savez(path,nodes=nodes,edges=edges,metric=np.eye(3),path_offsets=np.r_[0,np.cumsum([len(c) for c in curves])],
             full_paths=np.concatenate(curves) if curves else np.zeros((0,3)))
    return {'nodes':nodes,'edges':edges}


def anchor_counts(row):
    return row['common_anchor_tp'],row['common_anchor_fp'],row['common_anchor_fn']


def test_perfect_standalone_ring_scores_anchor_f1_one(tmp_path):
    # a pure degree-2 ring has one virtual centroid anchor, counted on both sides (was FP = -1, Anchor F1 = 2)
    t=np.linspace(0,2*np.pi,9)[:-1];ring=np.c_[5+2*np.cos(t),5+2*np.sin(t),np.zeros(8)]
    prediction=graph_cache(tmp_path/'ring.npz',ring,[(i,(i+1)%8) for i in range(8)])
    row=evaluate_common_vessels(prediction,tmp_path/'ring.npz')
    assert anchor_counts(row)==(1,0,0)
    assert row['common_predicted_anchors']==row['common_target_anchors']==1 and row['common_anchor_count_abs_error']==0
    assert aggregate_common_vessels([row])['common_anchor_f1']==1


def test_unmatched_predicted_ring_is_a_false_positive(tmp_path):
    t=np.linspace(0,2*np.pi,9)[:-1];ring=np.c_[5+2*np.cos(t),5+2*np.sin(t),np.zeros(8)]
    graph_cache(tmp_path/'segment.npz',[[0.,0,0],[1.,0,0]],[(0,1)])
    nodes=np.r_[[[0.,0,0],[1.,0,0]],ring];edges=[(0,1)]+[(2+i,2+(i+1)%8) for i in range(8)]
    row=evaluate_common_vessels({'nodes':nodes,'edges':edges},tmp_path/'segment.npz')
    assert anchor_counts(row)==(2,1,0)


def test_isolated_anchors_can_be_matched(tmp_path):
    # include_isolated=True must keep isolates (was: a correct isolate was both an FP and an FN)
    nodes=[[0.,0,0],[2.,0,0],[7.,7,0]]
    prediction=graph_cache(tmp_path/'iso.npz',nodes,[(0,1)])
    row=evaluate_common_vessels(prediction,tmp_path/'iso.npz')
    assert anchor_counts(row)==(3,0,0)
    assert aggregate_common_vessels([row])['common_anchor_f1']==1 and aggregate_common_vessels([row])['common_branch_f1']==1
    far=evaluate_common_vessels({'nodes':[[0.,0,0],[2.,0,0],[9.,9,0]],'edges':[(0,1)]},tmp_path/'iso.npz')
    assert anchor_counts(far)==(2,1,1)
