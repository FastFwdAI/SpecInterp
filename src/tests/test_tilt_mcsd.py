"""CPU exhaustive node laws + tiny real model KV/GPU feasibility checks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from types import SimpleNamespace
from contextlib import nullcontext
SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
import verifiers as NativeVF
import tilt_mcsd as TM
P=SimpleNamespace(SOURCE=SOURCE,KIND="tilt-mcsd",plan_node=NativeVF.plan_node,
                  target=lambda p,q,s,K=1: TM.target(p,q,s,reference=True,K=K)[0], installed=nullcontext)

sys.path.insert(0,str(P.SOURCE/'tests'))
sys.path.insert(0,str(P.SOURCE/'kv'))
from enum_rng import enumerate_outcomes
import tree as TR
import verifiers as VF

OUT=Path(__file__).resolve().parents[1]/'validation_tilt_mcsd'


def nodes():
    cases=[([.7,.2,.1],[.1,.3,.6]),([1.,0.,0.],[0.,.5,.5]),([.5,.5,0.],[0.,.5,.5]),([.2,.3,.5],[.2,.3,.5]),([.01,.09,.9],[1.,0.,0.])]
    gen=torch.Generator().manual_seed(42)
    for _ in range(5):
        p=torch.rand(3,generator=gen,dtype=torch.float64);q=torch.rand(3,generator=gen,dtype=torch.float64)
        cases.append(((p/p.sum()).tolist(),(q/q.sum()).tolist()))
    worst=0.;count=0;leaves=0
    for a,b in cases:
        p=torch.tensor(a,dtype=torch.float64);q=torch.tensor(b,dtype=torch.float64)
        for s in [0.,1.,2.,3.,4.,8.]:
            for K in [1,2,4]:
                M=P.target(p,q,s,K=K)
                plan=P.plan_node(P.KIND,s,p,q,K)
                def sample(rng):
                    children=rng.children(q[None],K)[0].tolist()
                    return VF.decide(plan,children,rng)[1]
                dist,n=enumerate_outcomes(sample,max_leaves=100000)
                actual=torch.tensor([dist.get(i,0.) for i in range(3)],dtype=torch.float64)
                err=float((actual-M).abs().max());worst=max(worst,err)
                assert err<1e-12 and abs(sum(dist.values())-1)<1e-12
                count+=1;leaves+=n
    return dict(cases=count,enumerated_leaves=leaves,max_abs_output_law_error=worst)


def integration(device):
    import test_kv_engine as KT
    import kv.engine as E
    dev=torch.device(device)
    dtype=torch.float64 if device=='cpu' else torch.bfloat16
    torch.manual_seed(17)
    mt=KT.tiny_module(12,V=32,grid=(4,4),dtype=dtype,device=device)
    md=KT.tiny_module(11,V=32,grid=(4,4),dtype=dtype,device=device,like=mt)
    refd,reft=KT.cache_free(md,dev,'D'),KT.cache_free(mt,dev,'T')
    records=[]
    with torch.inference_mode(),P.installed():
        for graphs in ([False] if device=='cpu' else [False,True]):
            D,T=KT.kv_pair(md,mt,scratch=64,graphs=graphs,graph_bucket=64,strict_graphs=True,attn='sdpa',sdpa_backend='auto',chain_fast=True)
            for s in [0,1,2,3,4,8]:
                for seed in [17,29]:
                    common=dict(n_tokens=16,node_logs=False,round_opts=dict(graphs=graphs,merge=True))
                    outputs={}
                    for mode in ['sequential','batched']:
                        x,rounds=E.generate_kv(D,T,1,[2,2,1,1],f'{P.KIND}:{s}',TR.TorchRNG(seed),round_mode=mode,**common)
                        assert len(x)==16 and all(len(r['acc_children'])==r['flags'].count('a') for r in rounds)
                        outputs[mode]=x.tolist()
                        if s==0:
                            b,_=E.generate_kv(D,T,1,[2,2,1,1],'specinfer',TR.TorchRNG(seed),round_mode=mode,**common)
                            assert torch.equal(x,b),'s0 baseline mismatch'
                    assert outputs['sequential']==outputs['batched'],'sequential/batched mismatch'
                    if device=='cpu':
                        z,_=TR.generate(refd,reft,1,[2,2,1,1],f'{P.KIND}:{s}',TR.TorchRNG(seed),round_mode='sequential',**common)
                        assert z.tolist()==outputs['sequential'],'KV/cache-free mismatch'
                    records.append(dict(s=s,seed=seed,graphs=graphs,tokens=outputs['batched']))
    if device!='cpu':
        assert [r['tokens'] for r in records if r['graphs']]==[r['tokens'] for r in records if not r['graphs']], 'graph/eager mismatch'
    import round_gpu as RG
    if device!='cpu':
        assert RG.STATS['replays']>0 and not RG.GRAPHS.bad
        assert D.kv.stats['replays']>0 and T.kv.stats['replays']>0
    return dict(device=device,dtype=str(dtype),cases=len(records),tokens_per_case=16,tree=[2,2,1,1],s0_matches_specinfer=True,sequential_matches_batched=True,kv_matches_cache_free=True if device=='cpu' else None,graph_eager_match=True if device!='cpu' else None,round_stats=dict(RG.STATS),draft_stats=dict(D.kv.stats),target_stats=dict(T.kv.stats),records=records)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--device',default='cpu');a.add_argument('--out');args=a.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    before={str(p.relative_to(P.SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in P.SOURCE.rglob('*') if p.suffix in ['.py','.c','.h']}
    result=dict(scope='native dispatch, no full model quality/speed claim',device=args.device)
    if args.device=='cpu': result['node_checks']=nodes()
    else:
        p=torch.softmax(torch.randn(4,64,dtype=torch.float64),-1);q=torch.softmax(torch.randn(4,64,dtype=torch.float64),-1)
        errors=[float((P.target(p,q,s)-P.target(p.cuda(),q.cuda(),s).cpu()).abs().max()) for s in [0,1,2,3,4,8]]
        # Fused grid reductions use FP32; compare their law at its documented tolerance.
        assert max(errors)<(1e-4 if TM.FUSED else 1e-12)
        result['cpu_gpu_tilt_max_error']=max(errors)
    result['integration']=integration(args.device)
    assert all(hashlib.sha256((P.SOURCE/n).read_bytes()).hexdigest()==h for n,h in before.items())
    result['implementation_source_unchanged_during_tests']=True;result['status']='PASS'
    destination=Path(args.out) if args.out else OUT/f'results_{args.device}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n')
    result['integration'].pop('records')
    print(json.dumps(result,indent=2))
