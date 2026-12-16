#!/usr/bin/env python3
"""PRO-TEMP reanalysis. Historical archive mode is an audit of the archived
cohort, not a new institutional extraction. No identifiers or individual records
are included in any output. For a new formal run, use an authorised minimal CSV.
"""
import argparse, csv, io, zipfile, json, hashlib, platform
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
import scipy, statsmodels, statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable, Autoregressive
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STAGES=['Connection','Functional analysis','Emotional regulation','Confidence','Intention','Planning','Decision','Encouragement','Action','Reassessment','Maintenance','Well-being']
FLAGS=['conexao','raio_x_comportamento','regulacao_emocional','confianca','intencao','planejamento','decisao','encorajamento','acao','reavaliacao','manutencao','bem_estar']
ABBR=['CON','FA','ER','CF','IN','PL','DE','EN','AC','RE','MA','WB']
SEED=20261014; BIT=1<<np.arange(12); MS=np.arange(4096); ACTIVE=(MS[:,None]&BIT)>0; CENT=(ACTIVE@np.arange(1,13))/np.maximum(ACTIVE.sum(1),1)

def date(s):
 d=datetime.fromisoformat(s.replace('Z','+00:00'));return d.astimezone(timezone.utc).replace(tzinfo=None) if d.tzinfo else d

def load(path,historical):
 by=defaultdict(list);seen=set();raw=0;excluded=0;merged=[]
 if historical:
  z=zipfile.ZipFile(path);f=io.TextIOWrapper(z.open('02_BASE_ANALITICA_DESIDENTIFICADA/sessoes_unicas_desidentificadas.csv'),encoding='utf-8-sig')
 else:f=open(path,encoding='utf-8-sig',newline='')
 with f:
  reader=csv.DictReader(f)
  if not historical:
   req={'codigo_caso','codigo_sessao','codigo_profissional','data_sessao'}|set(FLAGS);allow=req|{'ordem_sessao','genero','indicador_duplicidade'}
   if not req<=set(reader.fieldnames) or not set(reader.fieldnames)<=allow:raise ValueError('Input must follow the approved minimal schema.')
  for r in reader:
   if historical:
    case,sid,ther,t,mask,k=r['case_id'],r['session_id'],r['therapist_id'],date(r['datetime_iso']),int(r['stage_mask_decimal']),int(r['merged_source_rows'])
    if sid in seen:raise ValueError('Non-unique archived session ID.')
   else:
    case,sid,ther=r['codigo_caso'],r['codigo_sessao'],r['codigo_profissional'];k=1
    try:t=date(r['data_sessao'])
    except (ValueError,AttributeError):excluded+=1;raw+=1;continue
    if not all(r[x] in ('0','1') for x in FLAGS):raise ValueError('Binary stage flags required; no silent imputation.')
    mask=sum(int(r[x])*(1<<i) for i,x in enumerate(FLAGS))
   raw+=k
   if not case or not sid or not ther or not mask:excluded+=k;continue
   if not 0<mask<4096 or not datetime(2023,2,27).date()<=t.date()<=datetime(2026,8,26).date():raise ValueError('Out-of-scope date or invalid mask.')
   seen.add(sid);by[case].append((t,ther,mask,k,sid))
 if not historical:
  for case,seq in by.items():
   groups=defaultdict(list)
   for row in seq:groups[row[0]].append(row)
   out=[]
   for t,rows in groups.items():
    if len(rows)>1:
     if len({r[1] for r in rows})!=1 or len({r[4] for r in rows})!=1:raise ValueError('Resolve same-time different encounters in source before merging.')
     mask=0
     for r in rows:mask|=r[2]
     out.append((t,rows[0][1],mask,len(rows),rows[0][4]))
    else:out+=rows
   by[case]=out
 if len(by)>271:raise ValueError('More than 271 cases; verify protocol scope.')
 S=[];T=[];P=[]
 for seq in by.values():
  seq.sort(key=lambda x:x[0]);S.append(np.array([x[2] for x in seq]));T.append(np.array([(x[0]-seq[0][0]).total_seconds()/86400 for x in seq]));P.append(np.array([x[1] for x in seq]));merged.extend(x[3] for x in seq)
 return S,T,P,dict(raw_source_rows=raw,unique_sessions=sum(map(len,S)),excess_duplicate_rows=sum(x-1 for x in merged),duplicate_groups=sum(x>1 for x in merged),excluded_rows=excluded,cases=len(S),therapists=len(set(np.concatenate(P))),source_name=path.name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),historical_archive=historical)

def div(a,b):return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)!=0)
def summ(o,n,low=False):
 n=np.array(n);n=n[np.isfinite(n)]
 if not len(n) or not np.isfinite(o):return dict(observed=None,null_mean=None,null_ci95=None,p=None,z=None,difference=None,n_null=0)
 mu=n.mean();sd=n.std(ddof=1);p=((n<=o+1e-12).sum()+1)/(len(n)+1) if low else ((n>=o-1e-12).sum()+1)/(len(n)+1)
 return dict(observed=float(o),null_mean=float(mu),null_ci95=np.quantile(n,[.025,.975]).tolist(),p=float(p),z=float((o-mu)/sd) if sd>1e-15 else None,difference=float(o-mu),n_null=len(n))
def csvout(path,header,rows):
 with open(path,'w',encoding='utf-8',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)

def lookup(S):
 masks=np.unique(np.concatenate(S));A=ACTIVE[masks].astype(int);I=A@A.T;J=I/(A.sum(1)[:,None]+A.sum(1)[None,:]-I);M=np.zeros_like(J);C=CENT[masks];L=np.full(4096,-1,int);L[masks]=np.arange(len(masks))
 for i,m in enumerate(masks):
  for j,n in enumerate(masks):M[i,j]=np.abs(np.flatnonzero(ACTIVE[m])[:,None]-np.flatnonzero(ACTIVE[n])[None,:]).min()
 return L,J,M,C,A

def temporal(S,L,J,M,C,A,B,seed):
 rng=np.random.default_rng(seed);r=np.zeros((B+1,11));nc=0;n=0;cw=np.zeros(B+1);succ=A[:,:-1]@A[:,1:].T;opp=A[:,:-1].sum(1)
 for s in S:
  if len(s)<2:continue
  a=L[s];n+=len(a)-1;nc+=1;x=np.vstack([a,a[np.argsort(rng.random((B,len(a))),axis=1)]]);u,v=x[:,:-1],x[:,1:];eq=u==v;j=J[u,v];d=C[v]-C[u]
  r+=np.column_stack([j.sum(1),eq.sum(1),np.where(eq,0,j).sum(1),(~eq).sum(1),M[u,v].sum(1),abs(d).sum(1),(d>1e-12).sum(1),(abs(d)<=1e-12).sum(1),(d< -1e-12).sum(1),succ[u,v].sum(1),opp[u].sum(1)]);cw+=j.mean(1)
 names=['jaccard','exact_repeat','nonidentical_jaccard','min_distance','abs_centroid_change','forward','stable','backward','canonical_successor_presence','equal_case_jaccard']
 a=np.column_stack([r[:,0]/n,r[:,1]/n,div(r[:,2],r[:,3]),r[:,4:9]/n,div(r[:,9],r[:,10]),cw/nc]);return a,names,{k:summ(a[0,i],a[1:,i],k in ('min_distance','abs_centroid_change')) for i,k in enumerate(names)}

def block(S,L,J,B,seed):
 # Shuffle maximal runs uniformly, rejecting permutations merging adjacent runs.
 rng=np.random.default_rng(seed);s=np.zeros((B+1,len(S)));n=np.zeros(len(S),int);acc=[]
 for k,seq in enumerate(S):
  x=L[seq];x=x[np.r_[True,x[1:]!=x[:-1]]];r=len(x)
  if r<2:continue
  n[k]=r-1;s[0,k]=J[x[:-1],x[1:]].sum();filled=0;attempt=0
  while filled<B:
   batch=min(65536,max(256,3*(B-filled)));p=x[np.argsort(rng.random((batch,r)),axis=1)];p=p[(p[:,1:]!=p[:,:-1]).all(1)];take=min(len(p),B-filled);attempt+=batch
   if take:s[1+filled:1+filled+take,k]=J[p[:take,:-1],p[:take,1:]].sum(1);filled+=take
   if attempt>20_000_000:raise RuntimeError('Rejection sampler inefficient; exact conditional sampler required.')
  acc.append(B/attempt)
 return s,n,min(acc) if acc else None

def tensors(S):
 mats=[];opp=[];hit=[];un=[]
 for s in S:
  A=ACTIVE[s[:-1]].astype('int64');B=ACTIVE[s[1:]].astype('int64');Z=1-A;new=Z*B;M=A.T@new;E=A.T@Z
  mats.append(M);opp.append(np.einsum('pi,pj,pk->ijk',A,Z,Z,optimize=True));hit.append(np.einsum('pi,pj,pk->ijk',A,Z,new,optimize=True));un.append([np.diag(M,1).sum(),np.diag(E,1).sum(),np.diag(M,-1).sum(),np.diag(E,-1).sum()])
 return tuple(np.array(x) for x in (mats,opp,hit,un))

def eval_orders(M,O,H,orders,D):
 p,i,s=orders[:,:-2],orders[:,1:-1],orders[:,2:];n=O[i,p,s].sum(1);a=H[i,p,s].sum(1);b=H[i,s,p].sum(1)
 cost=np.einsum('bij,ij->b',D,M)/M.sum() if M.sum() else np.full(len(orders),np.nan)
 return cost,div(a-b,n),np.column_stack([a,b,n])

def split(S,T,P,mode):
 out=[];ci=[];ti=[]
 for i,(s,t,p) in enumerate(zip(S,T,P)):
  cuts=np.flatnonzero(np.diff(t)>21+1e-9)+1 if mode=='gap' else np.flatnonzero(p[1:]!=p[:-1])+1
  for ix in np.split(np.arange(len(s)),cuts):
   if len(ix)>1:out.append(s[ix]);ci.append(i);ti.append(p[ix[0]])
 return out,np.array(ci),np.array(ti)

BITS=(MS[:,None]&BIT)>0;II,JJ=np.triu_indices(12,1);CUT=(BITS[:,II]!=BITS[:,JJ]).astype(float);GROUPS=[MS[BITS.sum(1)==k] for k in range(13)]
def seriation(mats):
 mats=np.array(mats);b=len(mats);W=(mats+mats.transpose(0,2,1))[:,II,JJ];c=W@CUT.T;dp=np.full((b,4096),np.inf);dp[:,0]=0;parents=np.full((b,4096),-1,np.int8)
 for k in range(1,13):
  ids=GROUPS[k];prev=ids[:,None]^BIT;v=dp[:,prev]+c[:,prev];v=np.where(BITS[ids][None,:,:],v,np.inf);parents[:,ids]=v.argmin(2);dp[:,ids]=v.min(2)
 order=np.empty((b,12),int);m=np.full(b,4095,int);r=np.arange(b)
 for k in range(11,-1,-1):v=parents[r,m].astype(int);order[:,k]=v;m^=BIT[v]
 inv=(order[:,II]>order[:,JJ]).sum(1);rev=inv>33;order[rev]=order[rev,::-1];return order,div(dp[:,-1],mats.sum((1,2))),1-2*np.minimum(inv,66-inv)/66

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--historical-archive',action='store_true');p.add_argument('--time-permutations',type=int,default=5000);p.add_argument('--label-permutations',type=int,default=10000);p.add_argument('--bootstraps',type=int,default=10000);p.add_argument('--seriation-bootstraps',type=int,default=1000);p.add_argument('--seed',type=int,default=SEED);a=p.parse_args();o=a.output;o.mkdir(parents=True,exist_ok=True)
 S,T,P,meta=load(a.input,a.historical_archive);N=len(S);B=a.time_permutations;K=a.label_permutations;seed=a.seed;lengths=np.array(list(map(len,S)));gaps=np.concatenate([np.diff(t) for t in T]);L,J,M,C,A=lookup(S)
 print('Sample:',meta['cases'],meta['unique_sessions'],meta['therapists'],flush=True)
 arr,names,tem=temporal(S,L,J,M,C,A,B,seed);j=tem['jaccard'];r0=arr[1:,1].mean();r1=arr[0,1];q0=(j['null_mean']-r0)/(1-r0);q1=arr[0,2];sh=(r1-r0)*(1-(q0+q1)/2)/(j['observed']-j['null_mean'])
 print('Jaccard',j,'Shapley',sh,flush=True)
 bs,bn,accept=block(S,L,J,B,seed+1);bstat=summ(bs[0].sum()/bn.sum(),bs[1:].sum(1)/bn.sum());print('Strict blocks',bstat,flush=True)
 mats,O,H,U=tensors(S);rng=np.random.default_rng(seed+2);orders=np.vstack([np.arange(12),np.argsort(rng.random((K,12)),axis=1)]);pos=np.argsort(orders,axis=1);D=abs(pos[:,:,None]-pos[:,None,:]);cost,dire,matched=eval_orders(mats.sum(0),O.sum(0),H.sum(0),orders,D);cs=summ(cost[0],cost[1:],True);ds=summ(dire[0],dire[1:]);ds["p_two_sided_zero"] = float((1+np.sum(np.abs(dire[1:])>=abs(dire[0])-1e-12))/(K+1));valid=mats.sum((1,2))>0;cw=np.einsum('bij,ij->b',D,(mats[valid]/mats[valid].sum((1,2))[:,None,None]).mean(0));csw=summ(cw[0],cw[1:],True)
 ii=np.arange(1,11);pp=ii-1;ss=ii+1;mr=np.column_stack([H[:,ii,pp,ss].sum(1),H[:,ii,ss,pp].sum(1),O[:,ii,pp,ss].sum(1)]);rng=np.random.default_rng(seed+4);bm=mr[rng.integers(N,size=(a.bootstraps,N))].sum(1);mb=np.column_stack([div(bm[:,0],bm[:,2]),div(bm[:,1],bm[:,2]),div(bm[:,0]-bm[:,1],bm[:,2]),div(bm[:,0],bm[:,1])]);m=matched[0];u=U.sum(0); eligible_m=mr[:,2]>0; case_rd=(mr[eligible_m,0]-mr[eligible_m,1])/mr[eligible_m,2]; cb=case_rd[np.random.default_rng(seed+14).integers(len(case_rd),size=(a.bootstraps,len(case_rd)))].mean(1)
 print('Order',cs,'Matched direction',ds,flush=True)
 def sens(label,S,cids,bs,bn,M,O,H,sel=None):
  sel=np.ones(len(S),bool) if sel is None else sel;co,di,ma=eval_orders(M[sel].sum(0),O[sel].sum(0),H[sel].sum(0),orders,D);den=bn[sel].sum();bj=summ(bs[0,sel].sum()/den,bs[1:,sel].sum(1)/den) if den else summ(np.nan,[])
  return dict(subset=label,cases=len(set(cids[sel])),pairs=sum(len(s)-1 for s,v in zip(S,sel) if v),nonidentical_jaccard=bj,order_cost=summ(co[0],co[1:],True),matched_direction=summ(di[0],di[1:]),matched_counts=ma[0].tolist())
 cids=np.arange(N);sensitivities=[sens('All cases',S,cids,bs,bn,mats,O,H),sens('Exclude longest case',S,cids,bs,bn,mats,O,H,cids!=lengths.argmax()),sens('Exclude lengths above 95th percentile',S,cids,bs,bn,mats,O,H,lengths<=np.quantile(lengths,.95)),sens('Exclude cases >25 sessions',S,cids,bs,bn,mats,O,H,lengths<=25)]
 short,sc,_=split(S,T,P,'gap');sbs,sbn,_=block(short,L,J,B,seed+10);sM,sO,sH,_=tensors(short);sensitivities.append(sens('Intervals <=21 days (split at longer gaps)',short,sc,sbs,sbn,sM,sO,sH))
 ther,tc,tp=split(S,T,P,'therapist');tbs,tbn,_=block(ther,L,J,B,seed+11);tM,tO,tH,_=tensors(ther);keys=sorted(set(tp),key=lambda k:(-sum(len(s)-1 for s,p in zip(ther,tp) if k==p),str(k)));loo=[];therout=[]
 for k,key in enumerate(keys):
  loo.append(sens(f'Omit therapist rank {k+1:02d}',ther,tc,tbs,tbn,tM,tO,tH,tp!=key))
  if sum(len(s)-1 for s,p in zip(ther,tp) if key==p)>=20:therout.append(sens(f'Therapist rank {k+1:02d}',ther,tc,tbs,tbn,tM,tO,tH,tp==key))
 print('Sensitivity done',flush=True)
 oo,oc,ot=seriation(mats.sum(0)[None]);bo=[];bc=[];bt=[];rng=np.random.default_rng(seed+12)
 for start in range(0,a.seriation_bootstraps,100):
  n=min(100,a.seriation_bootstraps-start);w=rng.multinomial(N,np.ones(N)/N,size=n);x,y,z=seriation(np.einsum('bc,cij->bij',w,mats));bo.extend(x);bc.extend(y);bt.extend(z)
 bo=np.array(bo);bp=np.argsort(bo,axis=1)+1;ser=dict(order=(oo[0]+1).tolist(),cost=float(oc[0]),tau=float(ot[0]),bootstrap_replicates=len(bo),tau_median=float(np.median(bt)),tau_ci95=np.quantile(bt,[.025,.975]).tolist(),intention_at_or_before_3=float(np.mean(bp[:,4]<=3)),decision_after_action=float(np.mean(bp[:,6]>bp[:,8])),position_median=np.median(bp,axis=0).tolist(),position_ci95=np.quantile(bp,[.025,.975],axis=0).T.tolist());print('Seriation',ser,flush=True)
 obs=mats.sum(0);exp=np.zeros((12,12))
 for s in S:
  if len(s)<2:continue
  A=ACTIVE[s].astype(int);exp+=(A.T@(1-A))*A.sum(0)[None,:]/len(s)
 of=div(obs,obs.sum(1)[:,None]);ef=div(exp,exp.sum(1)[:,None]);ratio=div(of,ef);mask=(exp>=5)&(obs.sum(1)[:,None]>0)&(ef>0)
 fl=np.array([CENT[s[-1]]-CENT[s[0]] for s in S if len(s)>=2]);rng=np.random.default_rng(seed+6);fb=fl[rng.integers(len(fl),size=(a.bootstraps,len(fl)))].mean(1)
 sel=[s for s in S if len(s)>=3 and s[0]&1];sl=[];ns=np.zeros(B);rng=np.random.default_rng(seed+7)
 for s in sel:
  y=CENT[s];x=np.log(np.arange(1,len(s)+1));x-=x.mean();den=x@x;sl.append(y@x/den);tail=y[1:][np.argsort(rng.random((B,len(s)-1)),axis=1)];ns+=np.column_stack([np.full(B,y[0]),tail])@x/den
 fixed=summ(np.mean(sl),ns/len(sel))
 def gee(ss,log,ar):
  y=np.concatenate([CENT[s] for s in ss]);t=np.concatenate([np.arange(1,len(s)+1) for s in ss]);g=np.repeat(np.arange(len(ss)),list(map(len,ss)));x=np.log(t) if log else t;fit=sm.GEE(y,sm.add_constant(x),groups=g,time=t,family=sm.families.Gaussian(),cov_struct=Autoregressive(grid=True) if ar else Exchangeable()).fit();return dict(beta=float(fit.params[1]),ci95=fit.conf_int()[1].tolist(),p=float(fit.pvalues[1]),cases=len(ss),sessions=len(y),working_correlation=float(fit.cov_struct.dep_params))
 g=gee([s for s in S if len(s)>=2 and s[0]&1],False,False);glog=gee(sel,True,True)
 stages=ACTIVE[np.concatenate(S)];exposed=np.sum([ACTIVE[s].any(0) for s in S],axis=0);st=[[i+1,STAGES[i],int(stages[:,i].sum()),float(stages[:,i].mean()*100),int(exposed[i])] for i in range(12)];at=[]
 for i in range(max(map(len,sel))):
  v=[CENT[s[i]] for s in sel if len(s)>i]
  if len(v)>=10:at.append([i+1,len(v),float(np.mean(v))])
 meta.update(dict(pairs=len(gaps),cases_with_two_plus=int((lengths>=2).sum()),sessions_median=float(np.median(lengths)),sessions_iqr=np.quantile(lengths,[.25,.75]).tolist(),sessions_range=[int(lengths.min()),int(lengths.max())],multi_stage_sessions=int((stages.sum(1)>1).sum()),multi_stage_rate=float((stages.sum(1)>1).mean()),stage_activations=int(stages.sum()),gap_median=float(np.median(gaps)),gap_iqr=np.quantile(gaps,[.25,.75]).tolist(),gap_le21_n=int((gaps<=21+1e-9).sum()),cross_therapist_pairs=int(sum((p[1:]!=p[:-1]).sum() for p in P)),gender_used=False,age_used=False,demands_used=False))
 R=dict(status='Historical-cohort technical reanalysis; verify institutional provenance and protocol scope/timing before submission' if a.historical_archive else 'Authorised-schema CSV computation; investigator verifies provenance and protocol compliance',run_utc=datetime.now(timezone.utc).isoformat(),software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__,matplotlib=matplotlib.__version__),seed=seed,sample=meta,protocol_primary=j,temporal=tem,shapley=dict(exact_repeat_share=float(sh),residual_similarity_share=float(1-sh),null_pooled_nonidentical_jaccard=float(q0)),strict_block_null=bstat,strict_block_min_sampling_acceptance=accept,order_cost=cs,case_weighted_order_cost=csw,random_orders_distinct=len(np.unique(orders[1:],axis=0)),seriation=ser,matched_direction=ds,matched_direction_counts=m.tolist(),case_weighted_matched_direction=dict(n=int(eligible_m.sum()),mean=float(case_rd.mean()),ci95=np.quantile(cb,[.025,.975]).tolist()),matched_successor_rate=float(m[0]/m[2]),matched_predecessor_rate=float(m[1]/m[2]),matched_rr=float(m[0]/m[1]),matched_rr_ci95=np.nanquantile(mb[:,3],[.025,.975]).tolist(),matched_rd_ci95=np.nanquantile(mb[:,2],[.025,.975]).tolist(),unmatched_counts=u.tolist(),unmatched_rr=float((u[0]/u[1])/(u[2]/u[3])),sensitivity=sensitivities,leave_one_therapist_out=loo,therapist_aggregates_at_least20_pairs=therout,first_last=dict(mean=float(fl.mean()),ci95=np.quantile(fb,[.025,.975]).tolist(),n=len(fl)),fixed_first_log_slope=fixed,fixed_first_cases=len(sel),gee_approved_linear=g,gee_supportive_log_ar1=glog,stages=st,at_risk=at)
 (o/'resultados_agregados.json').write_text(json.dumps(R,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 csvout(o/'permutacoes_temporais.csv',['replicate']+names,[[i,*v] for i,v in enumerate(arr[1:],1)]);csvout(o/'permutacoes_rotulos.csv',['replicate','order','transition_cost','case_weighted_cost','matched_difference','successor_hits','predecessor_hits','matched_opportunities'],[[i,'-'.join(map(str,z+1)),c,w,d,*m] for i,(z,c,w,d,m) in enumerate(zip(orders[1:],cost[1:],cw[1:],dire[1:],matched[1:]),1)]);csvout(o/'permutacoes_blocos_estritos.csv',['replicate','nonidentical_jaccard'],enumerate(bs[1:].sum(1)/bn.sum(),1));csvout(o/'bootstrap_seriacao.csv',['replicate','order','optimum_cost','kendall_tau'],[[i,'-'.join(map(str,z+1)),c,t] for i,(z,c,t) in enumerate(zip(bo,bc,bt),1)]);csvout(o/'bootstrap_direcionalidade.csv',['replicate','successor_rate','predecessor_rate','risk_difference','risk_ratio'],[[i,*v] for i,v in enumerate(mb,1)]);csvout(o/'bootstrap_primeira_ultima.csv',['replicate','mean_change'],enumerate(fb,1));csvout(o/'nulo_primeira_fixa.csv',['replicate','log_slope'],enumerate(ns/len(sel),1));csvout(o/'uso_etapas.csv',['stage','label','sessions','percent','cases_exposed'],st);csvout(o/'connection_entry_at_risk.csv',['session','cases','mean_centroid'],at)
 header=['subset','cases','pairs','nonidentical_j_observed','nonidentical_j_null','p_block','cost_observed','cost_null','p_cost','matched_rd','matched_rd_null','p_direction','successor_hits','predecessor_hits','opportunities']
 for fn,items in [('sensibilidades.csv',sensitivities),('leave_one_therapist_out.csv',loo),('heterogeneidade_terapeutas_interno.csv',therout)]:csvout(o/fn,header,[[x['subset'],x['cases'],x['pairs'],*[y for k in ['nonidentical_jaccard','order_cost','matched_direction'] for y in [x[k]['observed'],x[k]['null_mean'],x[k]['p']]],*x['matched_counts']] for x in items])
 csvout(o/'matriz_ativacoes_normalizada.csv',['origin','target','observed_count','expected_count','observed_row_fraction','expected_row_fraction','conditional_ratio','display_mask'],[[STAGES[i],STAGES[j],int(obs[i,j]),float(exp[i,j]),float(of[i,j]) if np.isfinite(of[i,j]) else '',float(ef[i,j]) if np.isfinite(ef[i,j]) else '',float(ratio[i,j]) if np.isfinite(ratio[i,j]) else '',int(mask[i,j])] for i in range(12) for j in range(12)])
 plt.figure(figsize=(8,4.5));plt.hist(cost[1:],bins=45);plt.axvline(cost[0],ls='--',label=f'Canonical: {cost[0]:.3f}');plt.axvline(oc[0],ls=':',label=f'Empirical optimum: {oc[0]:.3f}');plt.xlabel('Mean ordinal distance of new activations');plt.ylabel('Random label orders');plt.legend();plt.tight_layout();plt.savefig(o/'Figure_1_order_cost.png',dpi=300);plt.close()
 plt.figure(figsize=(8,4.5));v=[j['observed'],j['null_mean'],bstat['observed'],bstat['null_mean']];err=[[0,j['null_mean']-j['null_ci95'][0],0,bstat['null_mean']-bstat['null_ci95'][0]],[0,j['null_ci95'][1]-j['null_mean'],0,bstat['null_ci95'][1]-bstat['null_mean']]];plt.bar(range(4),v,yerr=err,capsize=4);plt.xticks(range(4),['All pairs\nobserved','All pairs\nshuffled','Non-identical\nobserved','Non-identical\nstrict run null']);plt.ylabel('Mean Jaccard similarity');plt.ylim(0,max(v)*1.18);plt.tight_layout();plt.savefig(o/'Figure_2_continuity.png',dpi=300);plt.close()
 plt.figure(figsize=(8,6));z=np.where(mask&(obs>0),np.log2(np.maximum(ratio,1e-4)),np.nan);im=plt.imshow(z,vmin=-3,vmax=3,cmap='RdBu_r');plt.xticks(range(12),ABBR);plt.yticks(range(12),ABBR);plt.xlabel('Newly activated stage');plt.ylabel('Origin stage');plt.colorbar(im,label='log2 conditional observed / expected');
 for i in range(12):
  for j in range(12):
   if mask[i,j] and obs[i,j]==0:plt.text(j,i,'0',ha='center',va='center',fontsize=7)
 plt.tight_layout();plt.savefig(o/'Figure_3_activation_enrichment.png',dpi=300);plt.close()
 plt.figure(figsize=(8,4.5));plt.hist(dire[1:]*100,bins=40);plt.axvline(dire[0]*100,ls='--',label=f'Canonical: {100*dire[0]:.2f} pp');plt.xlabel('Matched successor minus predecessor rate (percentage points)');plt.ylabel('Random label orders');plt.legend();plt.tight_layout();plt.savefig(o/'Figure_4_directionality.png',dpi=300);plt.close()
 plt.figure(figsize=(8,4.5));plt.boxplot(bp,tick_labels=ABBR,showfliers=False);plt.plot(np.arange(1,13),np.arange(1,13),ls='--',label='Canonical positions');plt.ylabel('Empirical position in case bootstrap');plt.legend();plt.tight_layout();plt.savefig(o/'Figure_S1_seriation_stability.png',dpi=300);plt.close();print('DONE',flush=True)
if __name__=='__main__':main()
