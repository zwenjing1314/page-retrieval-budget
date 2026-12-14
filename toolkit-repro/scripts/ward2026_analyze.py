"""Verify frozen rankings and compare both prespecified Ward capacities."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from ward2026_experiment import ROOT, BASES, METHOD, METRICS, load, save, tsv, source_checks
from prb_cache import digest
from ac_semantic_compare import read_rankings


def read_rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return {r['query_id']:{m:float(r[m]) for m in METRICS} for r in csv.DictReader(f,delimiter='\t')}


def independent_metrics(ids, rels):
    positive={p for p,v in rels.items() if v>0}
    assert positive and set(rels.values())=={2}
    return {**{f'NDCG@{k}':math.fsum(1/math.log2(i+2) for i,p in enumerate(ids[:k]) if p in positive)/
            math.fsum(1/math.log2(i+2) for i in range(min(k,len(positive)))) for k in (5,10)},
            **{f'Recall@{k}':len(set(ids[:k])&positive)/len(positive) for k in (5,10,100)}}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('record',type=Path);ap.add_argument('--output-name',default='analysis')
    args=ap.parse_args();record=args.record.resolve();out=record/args.output_name;out.mkdir(exist_ok=False)
    start=time.perf_counter()
    run=load(record/'report.json');assert run['status']=='PASS'
    source_checks(record)
    assert run['plan_sha256']==digest(record/'plan.json')
    for rel,sha in run['code_sha256'].items():assert digest(ROOT/rel)==sha==digest(record/'code'/rel)
    qrels=load(record/'qrels.json');qids=sorted(qrels,key=int)
    assert len(qids)==232 and '0' in qids and sum(map(len,qrels.values()))==3628
    mapping=load(record/'page-id-mapping.json');page_ids={str(x['point_id']) for x in mapping}
    paths={name:ROOT/'records'/folder for name,folder in BASES.items()}
    new={k:METHOD+f' (K={k})' for k in (34,128)}
    paths.update({new[k]:record/f'k{k}' for k in new})
    values={};ranks={};identities={}
    for name,path in paths.items():
        rep=load(path/'report.json')
        assert rep['status']=='PASS' and rep['completed_queries']==232
        for fname,sha in rep.get('artifact_sha256',{}).items():assert digest(path/fname)==sha
        if name in BASES:
            for fname,sha in load(record/'input-validation.json')['old_method_source_hashes'][name].items():
                assert digest(path/fname)==sha
        values[name]=read_rows(path/'per-query.tsv')
        rank_file=path/('rankings.json' if (path/'rankings.json').exists() else 'rankings.jsonl')
        ranks[name]=read_rankings(rank_file)
        assert set(values[name])==set(ranks[name])==set(qids)
        for q in qids:
            ids=ranks[name][q]
            assert len(ids)==len(set(ids))==100 and set(ids)<=page_ids
            recalculated=independent_metrics(ids,qrels[q])
            assert all(abs(recalculated[m]-values[name][q][m])<1e-12 for m in METRICS)
        assert all(abs(math.fsum(values[name][q][m] for q in qids)/232-rep['aggregate_metrics'][m])<1e-12 for m in METRICS)
        identities[name]=dict(record=str(path),report_sha256=digest(path/'report.json'),
                             rankings_sha256=digest(rank_file),per_query_sha256=digest(path/'per-query.tsv'))
    # Validate saved cache bytes, identical Ward trees and nested partitions;
    # compare old component memberships without calling its pooling code.
    manifests={k:load(record/f'k{k}/cache-manifest.json') for k in (34,128)}
    partitions=[]
    oldcache=ROOT/'records/ac-semantic-full-cache-20261109-124408-721631'
    oldmanifest={r['id']:r for r in load(oldcache/'manifest.json')}
    for rows in manifests.values():
        assert len(rows)==452 and {r['page_id'] for r in rows}=={str(x['corpus_id']) for x in mapping}
    for item34,item128 in zip(manifests[34],manifests[128]):
        pid=item34['page_id'];assert pid==item128['page_id']
        arrays={}
        for k,row in [(34,item34),(128,item128)]:
            fn=record/f'k{k}/cache'/pid/'vectors.npz'
            assert digest(fn)==row['pooled_npz_sha256']
            assert digest(ROOT/'cache/encoded-economics-v1/pages'/pid/'vectors.npz')==row['source_vectors_sha256']
            with np.load(fn,allow_pickle=False) as z:arrays[k]={name:z[name] for name in z.files}
            assert arrays[k]['pooled'].shape==(k,128) and np.isfinite(arrays[k]['pooled']).all()
            assert np.array_equal(np.bincount(arrays[k]['labels'],minlength=k),arrays[k]['group_sizes'])
            assert (arrays[k]['group_sizes']>0).all() and arrays[k]['group_sizes'].sum()==1024
        assert np.array_equal(arrays[34]['linkage'],arrays[128]['linkage'])
        nested=all(len(np.unique(arrays[34]['labels'][arrays[128]['labels']==c]))==1 for c in range(128))
        assert nested
        oldfile=oldcache/'pages'/pid/'vectors.npz';assert digest(oldfile)==oldmanifest[pid]['pooled_sha256']
        with np.load(oldfile,allow_pickle=False) as z:old=z['token_cluster']
        newlab=arrays[34]['labels']
        table=np.zeros((34,34),dtype=np.int64);np.add.at(table,(old,newlab),1)
        equivalent=bool(np.all((table>0).sum(0)==1) and np.all((table>0).sum(1)==1))
        c2=lambda x:np.sum(x*(x-1)//2)
        disagreements=int(c2(table.sum(0))+c2(table.sum(1))-2*c2(table))
        partitions.append(dict(corpus_id=pid,new_capacity_trees_identical=True,new_capacity_partitions_nested=nested,
            old_and_new_k34_partition_identical=equivalent,pair_membership_disagreement_fraction=disagreements/(1024*1023/2)))
    tsv(out/'partition-comparison.tsv',partitions)
    aligned=load(ROOT/'records/hierarchical-two-stage-20261110-013230-b63a62/analysis-final/intent-mapping.json')
    groups=[list(row['query_ids'].values()) for row in aligned]
    assert len(groups)==58 and sorted((q for g in groups for q in g),key=int)==qids
    assert all(len(g)==4 and all(qrels[q]==qrels[g[0]] for q in g) for g in groups)
    save(out/'intent-mapping.json',aligned)
    sampled=np.random.default_rng(20261110).integers(0,58,size=(20000,58))
    comparisons={};delta_rows=[];intent_rows=[]
    for k,name in new.items():
        comparisons[name]={}
        for base in list(BASES)+([new[34]] if k==128 else []):
            kind=('capacity_change_same_definition' if base==new[34] else
                  'full_vs_compressed' if base==next(iter(BASES)) else
                  'same_34_vector_budget_different_implementation' if k==34 else 'definition_and_capacity_change')
            comp=dict(comparison_kind=kind,metrics={})
            for m in METRICS:
                ds={q:values[name][q][m]-values[base][q][m] for q in qids}
                ds={q:0.0 if abs(v)<=1e-12 else v for q,v in ds.items()}
                cluster=np.array([np.mean([ds[q] for q in g]) for g in groups])
                comp['metrics'][m]=dict(mean_delta=math.fsum(ds.values())/232,
                    higher=sum(v>0 for v in ds.values()),equal=sum(v==0 for v in ds.values()),lower=sum(v<0 for v in ds.values()),
                    intent_cluster_bootstrap_95pct_CI=np.percentile(cluster[sampled].mean(1),[2.5,97.5]).tolist())
            comparisons[name][base]=comp
            delta_rows.extend(dict(method=name,comparison=base,comparison_kind=kind,query_id=q,
                **{m:values[name][q][m]-values[base][q][m] for m in METRICS}) for q in qids)
            intent_rows.extend(dict(method=name,comparison=base,intent_index=info['intent_index'],
                **{m:float(np.mean([values[name][q][m]-values[base][q][m] for q in g])) for m in METRICS}) for info,g in zip(aligned,groups))
    tsv(out/'paired-per-query.tsv',delta_rows);tsv(out/'paired-per-intent.tsv',intent_rows)
    tsv(out/'all-per-query.tsv',[dict(method=name,query_id=q,**row) for name,rows in values.items() for q,row in rows.items()])
    aggregate={name:{m:math.fsum(rows[q][m] for q in qids)/232 for m in METRICS} for name,rows in values.items()}
    languages={}
    for lang in aligned[0]['query_ids']:
        ids=[row['query_ids'][lang] for row in aligned]
        languages[lang]={name:{m:math.fsum(rows[q][m] for q in ids)/58 for m in METRICS} for name,rows in values.items()}
    result=dict(status='PASS',aggregate_metrics=aggregate,paired_differences=comparisons,language_aggregate_metrics=languages,
        metric_recalculation='Independent equal-relevance nDCG/recall formulas agree <1e-12 for all rankings',
        sources=identities,plan_sha256=digest(record/'plan.json'),formal_report_sha256=digest(record/'report.json'),
        partition_diagnostics=dict(pages=452,all_new_capacity_trees_identical=True,all_new_capacity_cuts_nested=True,
            old_new_k34_identical_partition_pages=sum(r['old_and_new_k34_partition_identical'] for r in partitions),
            mean_old_new_k34_pair_disagreement=float(np.mean([r['pair_membership_disagreement_fraction'] for r in partitions])),
            limitation='Old-vs-new implementation bundle comparison; cannot isolate input normalization, geometry and cut rule individually'),
        bootstrap=dict(unit='58 verified underlying-intent clusters; four translations sampled together',replicates=20000,
                       seed=20261110,limitation='35 pointwise descriptive intervals, not simultaneous corrected intervals; no parameter/seed selection'),
        paper_reference=dict(source='Provided 2026 PDF table 4, author-reported only',full_ndcg5=0.505,p8_ndcg5=0.477,
                             strict_reproduction=False),analysis_wall_seconds=time.perf_counter()-start,
        analysis_script_sha256=digest(Path(__file__)))
    shutil.copy2(Path(__file__),out/Path(__file__).name)
    save(out/'report.json',result)
    save(out/'artifact-sha256.json',{p.name:digest(p) for p in out.iterdir() if p.is_file()})
    print(json.dumps(dict(aggregate_metrics=aggregate,partition_diagnostics=result['partition_diagnostics']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
