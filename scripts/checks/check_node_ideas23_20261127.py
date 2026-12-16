import sys, json, numpy as np, torch
from pathlib import Path
R=Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph'); sys.path[:0]=[str(R),str(R/'scripts')]
import dense_graph_20261030 as D
from node_heatmap_probe_20261030 import PLAN, make_dataset, collate, targets, focal
from data.loaders.synthetic_mri import SyntheticMRIDataset
entry=sys.argv[1]; plan=json.loads(PLAN.read_text())['datasets'][entry]
ds=make_dataset(entry, plan['train_ids'][:40], augment=True)
items=[ds[i] for i in range(0,40,5)]
images,nodes,edges,geometry=collate(items)
dev='cpu'
heat,off,peak,line=targets(nodes,geometry,dev,1.5)
# 1 guide endpoints vs nodes
gap=[]
for n,e,g in zip(nodes,edges,geometry):
    if len(e)==0: continue
    v=n*64; G=g['guides']*64
    d1=torch.minimum((G[:,0]-v[e[:,0]]).norm(dim=1)+(G[:,-1]-v[e[:,1]]).norm(dim=1),(G[:,0]-v[e[:,1]]).norm(dim=1)+(G[:,-1]-v[e[:,0]]).norm(dim=1))
    gap.append(d1)
gap=torch.cat(gap); print('guide end vs node gap (vox) median %.3f p95 %.3f max %.3f'%(gap.median(),gap.quantile(.95),gap.max()))
# 2 face rule vs cache boundary flags (unaugmented)
ds0=make_dataset(entry, plan['train_ids'][:200], augment=False); agree=tot=0; tb=0; tf=0
for r in ds0.records[:200]:
    z=np.load(r.graph.parent.parent/'spline'/f'{r.sample_id}.npz')
    v=z['nodes']*64; e=z['edges'].reshape(-1,2); deg=np.bincount(e.ravel(),minlength=len(v))
    face=np.minimum(v+0.5,63.5-v).min(1)<1.5; d1=deg==1; b=z['boundary'].astype(bool)
    tot+=d1.sum(); agree+=(face[d1]==b[d1]).sum(); tb+=(b&d1).sum(); tf+=(face&d1).sum()
print('deg-1 nodes',tot,'face-rule agrees with boundary flag %.4f'%(agree/tot),'flag',tb,'rule',tf)
# 3 vote loss with perfect votes
D.GUIDES_OF=[g['guides'].float()*64 for g in geometry]
votes=torch.zeros(len(nodes),6,64,64,64)
# build perfect votes from the same target routine: fill per voxel
import torch.nn.functional as F
for b in range(len(nodes)):
    e=edges[b].long().reshape(-1,2)
    if not len(e): continue
    v=nodes[b]*64; ends=v[e]; g=D.GUIDES_OF[b]
    dense=F.interpolate(g.transpose(1,2),size=256,mode='linear',align_corners=True).transpose(1,2)
    j=dense.round().clamp(0,63).long()
    for k in range(len(e)):
        for q in j[k]:
            votes[b,:3,q[0],q[1],q[2]]=ends[k,1]-q.float(); votes[b,3:,q[0],q[1],q[2]]=ends[k,0]-q.float()
print('vote loss perfect (swapped order) %.5f, zero votes %.3f'%(float(D.vote_loss(votes,nodes,edges,dev)),float(D.vote_loss(votes*0,nodes,edges,dev))))
# 4 density from perfect votes peaks near nodes
dens=D.vote_density(votes,line)
for b in range(3):
    dd=dens[b,0]; v=(nodes[b]*64)
    if not len(v): continue
    flat=dd.flatten(); top=flat.topk(min(len(v),20)).indices
    xyz=torch.stack([top//4096,(top//64)%64,top%64],1).float()
    dist=torch.cdist(xyz,v).min(1).values
    print('patch',b,'nodes',len(v),'top-density voxels within 1.5 vox of a node: %d/%d'%((dist<=1.5).sum(),len(top)))
# 5 focal_bags without bags == focal
logits=torch.randn(len(nodes),1,64,64,64)-3
print('focal %.6f focal_bags(no bags) %.6f'%(float(focal(logits,heat)),float(D.focal_bags(logits,heat,[[] for _ in nodes]))))
D.TERMINAL_BAG_MM=2.0
bags=D.terminal_bags(nodes,edges,geometry,dev)
nb=[len(x) for x in bags]; sz=[len(q) for x in bags for _,q in x]
print('terminal bags per patch',nb,'bag voxels median %d range %d-%d'%(np.median(sz),min(sz),max(sz)) if sz else 'none')
print('focal_bags with bags %.6f'%float(D.focal_bags(logits,heat,bags)))
# 6 fusion zero-init
D.VOTE=True
m=D.DenseGraph(backbone='unet'); m.eval()
with torch.no_grad():
    x=images[:1]; raw=m.unet(x); fused=m.forward_image(x)
print('fused == raw at init:', torch.allclose(raw,fused), 'votes shape', tuple(m.last_votes.shape))
