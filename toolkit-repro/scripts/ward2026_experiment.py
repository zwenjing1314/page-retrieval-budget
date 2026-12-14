"""Two fixed capacities, cache-only, compressed-only exact page retrieval."""
import os
for _name in ['HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_name] = '1'
import argparse
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
import json
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
import numpy as np
import psutil
import torch
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist
from qdrant_client import QdrantClient, models
from visual_rag.retrieval.multi_vector import MultiVectorRetriever
from ac_semantic_evaluate import metrics, local_reference
from prb_cache import digest
from ward2026_inputs import ROOT, CACHE, BASES, inputs, load
from ward2026_pooling import pool, normalized_input, independent_mean_check

METHOD = 'single-stage retrieval over 2026-paper-defined Hierarchical Clustering Pooling vectors'
METRICS = ('NDCG@5', 'NDCG@10', 'Recall@5', 'Recall@10', 'Recall@100')
CODE = ['scripts/ward2026_pooling.py', 'scripts/ward2026_inputs.py', 'scripts/ward2026_experiment.py',
        'scripts/prb_cache.py', 'scripts/ac_semantic_evaluate.py',
        'visual-rag-toolkit/visual_rag/retrieval/multi_vector.py',
        'visual-rag-toolkit/visual_rag/retrieval/single_stage.py',
        'visual-rag-toolkit/benchmarks/vidore_tatdqa_test/metrics.py']


def save(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def tsv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
        w.writeheader(); w.writerows(rows)


class MemoryProbe:
    def __enter__(self):
        self.process = psutil.Process()
        self.before = self.peak = self.process.memory_info().rss
        self.event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.event.wait(0.002):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.event.set(); self.thread.join()

    def result(self):
        return dict(rss_before_bytes=self.before, sampled_peak_rss_bytes=self.peak,
                    sampled_rss_increment_bytes=self.peak-self.before, interval_seconds=0.002)


def reference_ward_check(source, tree):
    """Small-input check of greedy minimum within-cluster SSE increments."""
    x = normalized_input(source).astype(np.float64)
    active = {i: [i] for i in range(len(x))}
    max_error = 0.0
    for step, row in enumerate(tree):
        ids = sorted(active)
        costs = {}
        for i, a in enumerate(ids):
            for b in ids[i+1:]:
                aa, bb = active[a], active[b]
                delta = len(aa)*len(bb)/(len(aa)+len(bb)) * np.sum((x[aa].mean(0)-x[bb].mean(0))**2)
                costs[(a,b)] = float(delta)
        a, b = sorted(int(v) for v in row[:2])
        chosen = costs[(a,b)]
        assert chosen <= min(costs.values())+1e-10
        error = abs(row[2]**2/2-chosen)
        assert error <= 1e-9
        max_error = max(max_error, error)
        active[len(x)+step] = active.pop(a)+active.pop(b)
    return max_error


def source_checks(record):
    audit = load(record/'source-audit.json')
    assert digest(Path(audit['paper']['path'])) == audit['paper']['sha256']
    for name, item in audit['source_files'].items():
        assert digest(Path(item['path'])) == item['sha256'] == digest(record/'sources'/name)
    for name, sha in audit['prior_scripts_preserved_not_run'].items():
        assert digest(ROOT.parent/name) == sha
    return audit


def pilot(record, plan, pages):
    out = record/'pilot'; out.mkdir(exist_ok=False)
    rows = []
    rng = np.random.default_rng(20261110)
    synthetic = {
        'no_tie_random': (rng.normal(size=(9,5)).astype(np.float32), 3),
        'equidistant_unit_basis': (np.eye(6, dtype=np.float32), 3),
        'duplicate_input_tie': (np.repeat(np.eye(2,4,dtype=np.float32), 4, axis=0), 5),
    }
    for name, (x,k) in synthetic.items():
        arrays, stats = pool(x,k)
        error = reference_ward_check(x, arrays['linkage'])
        independent_mean_check(x,arrays)
        again, _ = pool(x,k)
        assert all(np.array_equal(arrays[key],again[key]) for key in arrays)
        np.savez(out/(name+'.npz'), source=x, **arrays)
        rows.append(dict(case=name, status='PASS', **stats, brute_force_ward_cost_max_error=error))
    # Invalid vectors must fail visibly rather than create substitute vectors.
    try:
        pool(np.zeros((3,4),dtype=np.float32),2)
        raise AssertionError('Zero input was accepted')
    except ValueError as exc:
        assert 'Zero-norm' in str(exc)
    for k in plan['capacity_points']:
        for pid in plan['pilot_pages']:
            with MemoryProbe() as memory:
                arrays, stats = pool(pages[pid],k)
            assert stats['pooling_seconds'] < plan['pilot_limits']['max_seconds_per_page']
            assert memory.result()['sampled_rss_increment_bytes'] < plan['pilot_limits']['max_sampled_rss_increment_bytes']
            error = independent_mean_check(pages[pid], arrays)
            again, _ = pool(pages[pid],k)
            assert all(np.array_equal(arrays[key],again[key]) for key in arrays)
            # Euclidean condensed input is only a diagnostic mathematical
            # equivalence check; the actual implementation uses observations.
            ref_tree = linkage(pdist(normalized_input(pages[pid]).astype(np.float64), metric='euclidean'),method='ward')
            assert np.array_equal(arrays['linkage'], ref_tree)
            alternate = cut_tree(ref_tree,n_clusters=[k]).reshape(-1)
            assert np.array_equal(arrays['labels'][:,None]==arrays['labels'][None,:], alternate[:,None]==alternate[None,:])
            np.savez(out/f'k{k}-page-{pid}.npz', **arrays)
            row = dict(page_id=pid, status='PASS', **stats, **memory.result(), independent_raw_mean_max_error=error,
                       repeated_arrays_identical=True, euclidean_distance_reference_tree_identical=True,
                       scipy_cut_tree_partition_identical=True)
            rows.append(row)
            print(f'PILOT K={k} page={pid}: PASS {stats["pooling_seconds"]:.4f}s, RSS increment={memory.peak-memory.before}',flush=True)
    report = dict(status='PASS', rows=rows, code_sha256={p:digest(ROOT/p) for p in CODE},
                  plan_sha256=digest(record/'plan.json'), zero_input_rejected=True)
    save(out/'report.json', report)
    return report


def formal_variant(record, plan, k, pages, queries, qrels, mapping):
    out=record/f'k{k}'; (out/'cache').mkdir(parents=True,exist_ok=False)
    collection=record.name.replace('-','_')+f'_k{k}'
    field=f'paper2026_ward_embedding_k{k}'
    current_page=None; current_query=None
    started=time.perf_counter()
    rows=[]; pooled={}
    report=dict(status='STARTED', method=METHOD, implementation_label='按2026论文定义实现', k=k,
        collection=collection, field=field, completed_pages=0, completed_queries=0,
        full_vectors_stored=False, full_vectors_in_formal_scoring=False, model_loads=0, encoding_calls=0,
        old_pooling_calls=0, exact=True, top_k=100)
    try:
        for n,pid in enumerate(sorted(pages,key=int),1):
            current_page=pid
            with MemoryProbe() as memory:
                arrays, stats=pool(pages[pid],k)
            error=independent_mean_check(pages[pid],arrays)
            assert arrays['pooled'].shape==(k,128) and arrays['labels'].shape==(1024,)
            folder=out/'cache'/pid;folder.mkdir()
            np.savez(folder/'vectors.npz',**arrays)
            meta=dict(page_id=pid, source_vectors_sha256=digest(CACHE/'pages'/pid/'vectors.npz'),
                pooled_npz_sha256=digest(folder/'vectors.npz'), **stats, **memory.result(),
                independent_raw_mean_max_error=error)
            save(folder/'metadata.json',meta);rows.append(meta);pooled[pid]=arrays['pooled']
            report['completed_pages']=n
            if n%100==0 or n==452: print(f'K={k} pooled {n}/452',flush=True)
        save(out/'cache-manifest.json',rows)
        report.update(pooling_seconds=sum(r['pooling_seconds'] for r in rows),
            linkage_seconds=sum(r['linkage_seconds'] for r in rows),cache_build_wall_seconds=time.perf_counter()-started,
            actual_vectors=452*k,actual_vectors_per_page=k,bare_vector_bytes=452*k*128*2,
            nonfinite_values=0,empty_clusters=0,maximum_unit_norm_error=max(r['max_stored_unit_norm_error'] for r in rows),
            stored_norm_min=min(r['stored_norm_min'] for r in rows),stored_norm_max=max(r['stored_norm_max'] for r in rows),
            raw_mean_norm_min=min(r['raw_mean_norm_min'] for r in rows),raw_mean_norm_max=max(r['raw_mean_norm_max'] for r in rows),
            minimum_group_size=min(r['minimum_group_size'] for r in rows),maximum_group_size=max(r['maximum_group_size'] for r in rows),
            maximum_independent_mean_error=max(r['independent_raw_mean_max_error'] for r in rows),
            cut_boundary_tie_pages=[r['page_id'] for r in rows if r['exact_cut_boundary_tie']],
            natural_duplicate_representative_pages=[r['page_id'] for r in rows if r['distinct_stored_vector_rows']<k],
            sampled_pooling_peak_rss_bytes=max(r['sampled_peak_rss_bytes'] for r in rows),
            maximum_sampled_pooling_rss_increment_bytes=max(r['sampled_rss_increment_bytes'] for r in rows),
            pooling_seconds_per_page_min=min(r['pooling_seconds'] for r in rows),
            pooling_seconds_per_page_max=max(r['pooling_seconds'] for r in rows))
        with closing(QdrantClient(url='http://127.0.0.1:16333',trust_env=False,timeout=300)) as client:
            assert client.info().version=='1.14.1' and not client.collection_exists(collection)
            t=time.perf_counter()
            client.create_collection(collection_name=collection,vectors_config={field:models.VectorParams(
                size=128,distance=models.Distance.COSINE,datatype=models.Datatype.FLOAT16,on_disk=False,
                multivector_config=models.MultiVectorConfig(comparator=models.MultiVectorComparator.MAX_SIM))},
                hnsw_config=models.HnswConfigDiff(m=0,full_scan_threshold=10,on_disk=False),
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),on_disk_payload=False)
            by_point={str(row['point_id']):row for row in mapping}
            for row in mapping:
                pid=str(row['corpus_id'])
                client.upsert(collection_name=collection,wait=True,points=[models.PointStruct(id=row['point_id'],
                    vector={field:pooled[pid].tolist()},payload={'corpus_id':pid,'doc_id':row['doc_id'],'diagnostic':False})])
            report['collection_create_upload_seconds']=time.perf_counter()-t
            info=client.get_collection(collection)
            assert client.count(collection,exact=True).count==452 and info.status.value=='green'
            assert set(info.config.params.vectors)=={field} and info.indexed_vectors_count==0
            v=info.config.params.vectors[field]
            assert v.size==128 and v.distance==models.Distance.COSINE and v.datatype==models.Datatype.FLOAT16
            assert v.multivector_config.comparator==models.MultiVectorComparator.MAX_SIM and v.on_disk is False
            assert info.config.hnsw_config.m==0 and info.config.hnsw_config.full_scan_threshold==10
            assert info.config.optimizer_config.indexing_threshold==0 and info.config.quantization_config is None and v.quantization_config is None
            save(out/'collection.json',info.model_dump(mode='json'))
            offset=None;seen=set();maxerr=0.0;t=time.perf_counter()
            while True:
                batch,offset=client.scroll(collection_name=collection,offset=offset,limit=32,with_vectors=True,with_payload=True)
                for point in batch:
                    pid=str(point.id);assert pid in by_point and pid not in seen;seen.add(pid)
                    corpus=str(by_point[pid]['corpus_id'])
                    assert set(point.vector)=={field} and str(point.payload['corpus_id'])==corpus and point.payload['doc_id']==by_point[pid]['doc_id']
                    x=np.asarray(point.vector[field],dtype=np.float32);raw=pooled[corpus].astype(np.float32)
                    assert x.shape==(k,128) and np.isfinite(x).all()
                    err=float(np.max(np.abs(x-raw/np.linalg.norm(raw,axis=1,keepdims=True))))
                    assert err<=plan['correctness_tolerances']['qdrant_vector_readback_abs_error'];maxerr=max(maxerr,err)
                if offset is None:break
            assert seen==set(by_point)
            report.update(readback_seconds=time.perf_counter()-t,readback_max_error=maxerr,
                compressed_only_collection_verified=True,index_id_set_matches_official=True)

            class Checked:
                query=None
                calls=0
                def query_points(self,*args,**kwargs):
                    assert kwargs['collection_name']==collection and kwargs['using']==field and kwargs['limit']==100
                    assert kwargs['search_params'].exact and kwargs.get('prefetch') is None and kwargs.get('query_filter') is None
                    assert kwargs['with_payload'] is True and kwargs['with_vectors'] is False
                    assert np.array_equal(kwargs['query'],self.query.astype(np.float32))
                    self.calls+=1
                    return client.query_points(*args,**kwargs)
            checked=Checked()
            retriever=MultiVectorRetriever(collection_name=collection,qdrant_client=checked,embedder=object(),
                experimental_vector_name=field,request_timeout=300,max_retries=1)
            def search(q):
                checked.query=q
                return retriever.search_embedded(query_embedding=q,mode='single_experimental_tokens',top_k=100)
            diagnostics=[]
            for qid in plan['diagnostic_queries']:
                q=queries[qid];hits=search(q)
                refs=local_reference(q,{str(r['point_id']):pooled[str(r['corpus_id'])] for r in mapping})
                tolerance=plan['correctness_tolerances']['qdrant_score_per_query_token_abs_error']
                errors=[abs(h['score_final']-refs[str(h['id'])])/len(q) for h in hits]
                assert max(errors)<=tolerance
                ids=[str(h['id']) for h in hits]
                assert len(ids)==len(set(ids))==100
                min_ref=min(refs[p] for p in ids)
                assert max(refs[p] for p in set(refs)-set(ids))<=min_ref+2*tolerance*len(q)
                scores=[refs[p] for p in ids]
                assert all(min(scores[:i])+2*tolerance*len(q)>=scores[i] for i in range(1,100))
                expected=sorted(refs,key=lambda p:(-refs[p],p))
                row=dict(status='PASS',query_id=qid,max_score_error_per_token=max(errors),
                    all_page_fp32_scores=refs,returned_top100=ids,reference_top100=expected[:100],
                    top100_set_overlap=len(set(ids)&set(expected[:100])),
                    reference_boundary_score_gap=refs[expected[99]]-refs[expected[100]])
                save(out/f'diagnostic-{qid}.json',row);diagnostics.append(row)
            report['maximum_diagnostic_score_error_per_token']=max(r['max_score_error_per_token'] for r in diagnostics)
            print(f'K={k}: 452-point compressed-only readback and fixed-query MaxSim PASS',flush=True)
            results=[];t_all=time.perf_counter()
            with (out/'rankings.jsonl').open('x',encoding='utf-8') as f:
                for qid in sorted(queries,key=int):
                    current_query=qid
                    q=queries[qid];t=time.perf_counter();hits=search(q);seconds=time.perf_counter()-t
                    ids=[str(h['id']) for h in hits]
                    assert len(ids)==len(set(ids))==100 and set(ids)<=set(by_point)
                    assert all(math.isfinite(h['score_final']) for h in hits)
                    assert all(a['score_final']>=b['score_final'] for a,b in zip(hits,hits[1:]))
                    results.append(dict(query_id=qid,query_tokens=len(q),search_seconds=seconds,**metrics(ids,qrels[qid])))
                    f.write(json.dumps(dict(query_id=qid,hits=[dict(point_id=str(h['id']),score=h['score_final']) for h in hits]),allow_nan=False)+'\n')
                    report['completed_queries']+=1
            tsv(out/'per-query.tsv',results)
            report.update(status='PASS',formal_query_calls=232,diagnostic_query_calls=len(diagnostics),total_query_calls=checked.calls,
                evaluation_wall_seconds=time.perf_counter()-t_all,search_seconds=sum(r['search_seconds'] for r in results),
                aggregate_metrics={m:math.fsum(r[m] for r in results)/232 for m in METRICS},
                total_variant_wall_seconds=time.perf_counter()-started)
            print(f'K={k}: {report["aggregate_metrics"]}',flush=True)
    except Exception as exc:
        report.update(status='FAIL',error=str(exc),traceback=traceback.format_exc(),current_page=current_page,current_query=current_query)
        raise
    finally:
        report['artifact_sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        save(out/'report.json',report)
    return report


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--record',type=Path,required=True);ap.add_argument('--stage',choices=['pilot','formal'],required=True)
    args=ap.parse_args();record=args.record.resolve();plan=load(record/'plan.json')
    assert plan['capacity_points']==[34,128]
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=time.perf_counter()
    stamp=datetime.now(timezone.utc).isoformat()
    try:
        source_checks(record)
        pages,queries,qrels,mapping,official,validation,manifest=inputs(record)
        if args.stage=='pilot':
            save(record/'input-validation.json',validation);save(record/'source-cache-manifest.json',manifest)
            save(record/'page-id-mapping.json',mapping);save(record/'query-metadata.json',official);save(record/'qrels.json',qrels)
            save(record/'source-cache-profile.json',load(CACHE/'profile.json'))
            for rel in CODE:
                dest=record/'code'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
            pilot(record,plan,pages)
        else:
            accepted=load(record/'pilot/report.json')
            assert accepted['status']=='PASS' and accepted['plan_sha256']==digest(record/'plan.json')
            assert validation==load(record/'input-validation.json') and manifest==load(record/'source-cache-manifest.json')
            for rel,sha in accepted['code_sha256'].items():assert digest(ROOT/rel)==sha==digest(record/'code'/rel)
            reports=[formal_variant(record,plan,k,pages,queries,qrels,mapping) for k in plan['capacity_points']]
            source_checks(record)
            report=dict(status='PASS',variants=reports,counts=dict(pages=452,queries=232,qrels=3628),
                definition='按2026论文定义实现',model_loads=0,encoding_calls=0,old_pooling_calls=0,
                plan_sha256=digest(record/'plan.json'),source_audit_sha256=digest(record/'source-audit.json'),
                input_validation_sha256=digest(record/'input-validation.json'),code_sha256=accepted['code_sha256'],
                versions={p:version(p) for p in ['numpy','scipy','torch','qdrant-client','pyarrow','colpali-engine','transformers','peft','psutil']},
                python=sys.version,python_executable=sys.executable,
                git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                formal_wall_seconds=time.perf_counter()-start,formal_started_utc=stamp,
                formal_finished_utc=datetime.now(timezone.utc).isoformat(),
                scope='K34 and K128 only; single-stage compressed-only exact retrieval; no performance benchmark')
            save(record/'report.json',report)
        save(record/(args.stage+'-invocation.json'),dict(status='PASS',argv=sys.argv,python=sys.executable,
            cwd=str(Path.cwd()),started_utc=stamp,finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start))
    except Exception as exc:
        save(record/(args.stage+'-failure.json'),dict(status='FAIL',stage=args.stage,error=str(exc),traceback=traceback.format_exc(),
            argv=sys.argv,python=sys.executable,cwd=str(Path.cwd()),started_utc=stamp,wall_seconds=time.perf_counter()-start))
        raise


if __name__=='__main__':main()
