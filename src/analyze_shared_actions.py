"""Local single-page gains, one action per page, and independent whole-index rescoring."""
import argparse
from pathlib import Path
import numpy as np
import torch

from .build_shared_candidates import CONFIG, FOLDERS, record
from .build_merge_blocks import setup
from .diagnose_edits import ROOT, questions
from .encode_economics import save, sync_clock
from .score_shared_candidates import scan, check
from .utils.files import digest, load

DISCOUNT = 1/np.log2(np.arange(2,7))
IDEAL = np.cumsum(DISCOUNT)


def ndcg(order, truth):
    return np.take_along_axis(truth, order[:, :5], 1) @ DISCOUNT / IDEAL[truth.sum(1).clip(max=5)-1]


def local_gains(base, order, truth, delta, eps):
    """Construct the other five pages once per page capable of touching top five."""
    before = ndcg(order, truth)
    result = np.zeros_like(delta)
    gaps, events, moved = [], [], []
    for q, row in enumerate(order):
        # An edit outside this set cannot enter the first five.
        test = np.flatnonzero(base[q] + delta[q].max(axis=1) >= base[q, row[4]]-eps)
        for p in test:
            others = row[:6][row[:6] != p][:5]
            scores = base[q, p]+delta[q, p]
            diff = base[q, others][None, :] - scores[:, None]
            rank = ((diff > 0) | ((diff == 0) & (others < p))).sum(1)
            labels = truth[q, others]
            values = np.array([np.insert(labels, k, truth[q,p])[:5] @ DISCOUNT
                               for k in range(6)]) / IDEAL[min(truth[q].sum(), 5)-1]
            result[q,p] = values[rank] - before[q]
            changes = rank != rank[0]
            critical = (np.abs(diff).min(axis=1) < eps) & (delta[q,p] != 0)
            if changes.any() or critical.any():
                for k in np.flatnonzero(changes | critical):
                    events.append((q,p,k,int(rank[k]),int(critical[k])))
            if changes.any():
                gaps.append(float(np.abs(diff[changes]).min()))
                moved.append((q,p))
    result[abs(result)<1e-12] = 0
    assert not result[:,:,0].any()
    return result, np.asarray(events,dtype=int).reshape(-1,5), min(gaps, default=None)


def aggregate(by_query, groups):
    return np.stack([by_query[groups == i].mean(0) for i in np.unique(groups)])


def interval(v):
    return np.quantile(v, [0.025,0.975]).tolist()


def bootstrap(groups, cfg):
    n = len(np.unique(groups))
    rng = np.random.default_rng(cfg["seed"])
    sample = rng.integers(n, size=(cfg["draws"], n))
    weights = np.array([np.bincount(row, minlength=n) for row in sample], dtype=float)/n
    return weights


def summarize(scores, baseline, truth, g, fixed, weights, docs):
    order = np.argsort(-scores, kind="stable")
    base, before, original = baseline
    gain = ndcg(order, truth)
    diff = gain-before
    groups = aggregate(diff, g)
    q = np.arange(len(scores))[:,None]
    p, r, error, correct = fixed
    wrong = np.argsort(order)
    flip = wrong[q,p] > wrong[q,r]
    top, old = order[:,:5],original[:,:5]
    hit = np.zeros_like(truth)
    hit[q, top] = True
    prior = np.zeros_like(truth)
    prior[q, old] = True
    entered = (hit & ~prior & truth).sum(1)
    lost = (~hit & prior & truth).sum(1)
    recall = np.column_stack([truth[q,order[:,:k]].sum(1)/truth.sum(1) for k in [5,10,100]])
    pos_docs = [set(docs[row]) for row in truth]
    by_doc, leave = {}, {}
    for d in np.unique(docs):
        linked = np.array([d in ds for ds in pos_docs])
        by_doc[d] = dict(queries=int(linked.sum()), mean=float(diff[linked].mean()))
        kept = ~np.isin(g, np.unique(g[linked]))
        leave[d] = dict(queries=int(kept.sum()), mean=float(diff[kept].mean()) if kept.any() else None)
    active_docs = set(docs[np.where((hit ^ prior) & truth)[1]])
    # Include ranked positives that changed discount inside the top five.
    pos_move = truth & (hit | prior) & (wrong != np.argsort(original))
    helped_docs = sorted(set(docs[np.where(pos_move & (diff > 1e-12)[:, None])[1]]))
    result = dict(ndcg=float(gain.mean()), delta=float(groups.mean()), ci=interval(weights @ groups),
                  recall=recall.mean(0).tolist(), repaired=int((error & ~flip).sum()),
                  introduced=int((correct & flip).sum()), enters=int(entered.sum()), exits=int(lost.sum()),
                  top_changed=int((top!=old).any(1).sum()), improved=int((groups>1e-12).sum()),
                  worse=int((groups < -1e-12).sum()), positive_docs=sorted(active_docs),
                  docs_with_positive_movement_on_improved_queries=helped_docs,
                  without_best_group=float((groups.sum()-groups.max())/(len(groups)-1)),
                  by_linked_doc=by_doc, excluded_doc=leave)
    per_query = np.column_stack([gain, diff, recall, entered, lost, (error & ~flip).sum(1),
                                 (correct & flip).sum(1)])
    return result, order[:,:100].astype(np.int16), per_query


def select(gains, menu, valid, groups, weights, truth, tie):
    # Global menu columns are already ordered by slot, then member. Prefer zero for a tie.
    ids = np.sort(np.column_stack([np.zeros(len(menu), dtype=int), menu]), axis=1)
    page = np.arange(len(menu))[:, None]
    observed = gains[:, page, ids]
    means = aggregate(observed, groups)
    before_share = means.max(2).mean(0)
    free = observed.max(2).mean(0)
    scores = means.mean(0)
    best = scores.max(1)
    win = (scores >= best[:,None]-tie).argmax(1)
    choice = ids[page[:,0],win]
    chosen = observed[:,page[:,0],win]
    shared = chosen.mean(0)
    assert np.all(before_share+tie >= shared) and np.all(free+tie >= before_share)
    loss = before_share-shared
    active = np.where(np.any(means>tie, axis=(0,2)))[0]
    refit = np.zeros(len(weights))
    for j in active:
        refit += (weights @ means[:,j,:]).max(1)
    refit /= len(menu)
    local_fixed = aggregate(chosen.sum(1)/len(menu), groups)
    positive = (chosen*truth).mean(0)
    competitor = (chosen*~truth).mean(0)
    assert np.allclose(shared,positive+competitor)
    stats = dict(free_sum=float(free.sum()), independent_sum=float(before_share.sum()),
                 shared_sum=float(shared.sum()), shared_mean=float(shared.mean()),
                 common_mean=float(shared[valid].mean()) if valid.any() else None,
                 independent_pages=int((before_share>tie).sum()), shared_pages=int((shared>tie).sum()),
                 conflict_pages=int((loss>tie).sum()), gap_sum=float(loss.sum()),
                 gap_quantiles=np.percentile(loss, [0,50,90,99,100]).tolist(),
                 retained=float(shared.sum()/before_share.sum()) if before_share.sum()>tie else None,
                 pos_contribution=float(positive.sum()), unmarked_contribution=float(competitor.sum()),
                 max_page_share=float(shared.max()/shared.sum()) if shared.sum()>tie else None,
                 fixed_interval=interval(weights@local_fixed), reoptimized_interval=interval(refit))
    return stats, choice, np.column_stack([free,before_share,shared,loss,positive,competitor]), refit, local_fixed


def families(menu, table, ai, tangent):
    angles = []
    for i, row in enumerate(menu):
        if not row.any():
            continue
        assert row.min() > 0 and len(set(row)) == len(row)
        d = tangent[i,row-1]
        slot = table["slots"][i,row-1]
        both = np.triu(slot[:,None] == slot[None,:], k=1)
        if both.any():
            angles.extend(np.arccos((d@d.T)[both].clip(-1,1)))
    return np.percentile(angles,[5,50,95]).tolist() if angles else None


def analyze(cfg, name, src, saved, out):
    s = load(saved/"summary.json")
    check({saved/"scores.npz":s["scores"], saved/"changes.npy":s["changes"],
           src/"table.npz":load(src/"manifest.json")["table"]})
    with np.load(saved/"scores.npz") as z:
        cache = dict(z)
    with np.load(src/"table.npz") as z:
        table = dict(z)
    groups, truth, base = (cache[k] for k in ("group","truth","ward128"))
    weights = bootstrap(groups, cfg["bootstrap"])
    assert np.ptp(np.unique(groups, return_counts=True)[1]) == 0
    delta = np.load(saved/"changes.npy", mmap_mode="r")
    valid = table["eligible"] >= cfg["min_clusters"]
    ordering = np.argsort(-base, kind="stable")
    prior = ndcg(ordering, truth)
    comp = (base,prior,ordering)
    doc_key = "economics" if name=="economics" else "shiftproject_test"
    docs = np.array([row["source"] for row in load(ROOT/"role-coverage"/(doc_key+".json"))["pages"]])
    repeated_errors = np.array([len(x["error_groups"])>=2 for x in load(ROOT/"role-support"/(doc_key+".json"))])
    repeated = np.stack([truth[groups==i].any(0) for i in np.unique(groups)]).sum(0)
    categories = dict(repeated_error=repeated_errors, other=~repeated_errors, no_positive=repeated==0,
                      repeated_positive=repeated>=2, unique_positive=repeated==1)
    rank = np.argsort(-cache["full"], kind="stable")
    q = np.arange(len(base))[:,None]
    p, r = rank[:,:5].repeat(5, axis=1), np.tile(rank[:,5:10], (1,5))
    oriented = truth[q,p] & ~truth[q,r]
    gap = base[q,p]-base[q,r]
    eps = cfg["precision"]
    wrong, right = oriented & (gap < -eps), oriented & (gap > eps)
    fixed = p, r, wrong, right
    assert int(wrong.sum()) == s["wrong"]
    outside = truth & (np.argsort(ordering) >= 5)
    required = base[np.arange(len(base)), ordering[:,4]][:,None]-base
    metrics = dict(ward=float(prior.mean()), valid_pages=int(valid.sum()), outside=int(outside.sum()),
                   eligible_errors=int((wrong & valid[p]).sum()), eligible_opponents=int((wrong & valid[r]).sum()),
                   deploy={}, diagnostics={}, contrasts={}, precision=eps,
                   columns=["ndcg","difference","recall5","recall10","recall100","enters","exits","repaired","introduced"],
                   local_columns=["language_free","intent_free","shared","gap","positive","unmarked"])
    arrays = dict(keys=cache["keys"], group=groups, docs=docs, **categories)
    refs = np.fromfile(FOLDERS[name]/"ward128"/"pages.fp16",np.float16).reshape(len(docs),128,128)
    queries = questions(ROOT/(name+"-embeddings")/"queries.npz")
    assert list(queries) == list(cache["keys"])
    def summarize_one(key, scores):
        result, top, rows = summarize(scores, comp, truth, groups, fixed, weights, docs)
        arrays["top_"+key], arrays["query_"+key] = top, rows
        return result
    metrics["reference"] = summarize_one("ward128",base)
    metrics["full"] = summarize_one("full",cache["full"])
    for key in s["scans"]:
        result = summarize_one("deploy_"+key,cache[key])
        result["changed"] = int(np.count_nonzero(table["decision_"+key]))
        metrics["deploy"][key] = result
    pages = np.arange(len(docs))
    for ai, angle in enumerate(cfg["angles"]):
        gains, events, closest = local_gains(base, ordering, truth, delta[ai], eps)
        arrays[f"events_{ai}"] = events
        tie = cfg["utility_tie"]
        metrics["diagnostics"][str(angle)] = report = {}
        print(name, angle, "local changes or near ties",len(events), "closest rank gap", closest, flush=True)
        if events.size:
            # Recompute all potential top-five changes and close calls from the actual edited slots.
            t0 = sync_clock()
            max_err, corrected = 0., 0
            for i in np.unique(events[:,0]):
                sub = events[events[:,0]==i]
                for chunk in np.array_split(sub, (len(sub)+255)//256):
                    pp, kk = chunk[:,1], chunk[:,2]
                    data = refs[pp].copy()
                    data[np.arange(len(pp)), table["slots"][pp,kk-1]] = table["vectors"][pp,ai,kk-1]
                    exact = scan([queries[cache["keys"][i]]],torch.from_numpy(data).cuda().float())[0]
                    max_err = max(max_err, float(abs(exact-base[i,pp]-delta[ai,i,pp,kk]).max()))
                    for j, score in enumerate(exact):
                        row = base[i].copy()
                        row[pp[j]] = score
                        top = np.argsort(-row, kind="stable")[:5]
                        val = truth[i,top]@DISCOUNT/IDEAL[min(5,truth[i].sum())-1]-prior[i]
                        if abs(val-gains[i,pp[j],kk[j]]) > tie:
                            corrected += 1
                            gains[i,pp[j],kk[j]] = val
            assert max_err < eps
            metrics[f"local_checks_{ai}"] = dict(total=len(events), critical=int(events[:,4].sum()),
                 max_error=max_err, corrected=corrected, seconds=sync_clock()-t0)
        nz = np.nonzero(gains)
        arrays[f"nonzero_{ai}"] = np.column_stack([*nz,gains[nz]])
        fits, locked = {}, {}
        for scheme in load(src/"manifest.json")["schemes"]:
            key = f"oracle_{scheme}_{ai}"
            menu = table["menu_"+scheme][:,ai]
            info, choice, local, fit, fixed_local = select(gains,menu,valid,groups,weights,truth,tie)
            fits[scheme], locked[scheme] = fit, fixed_local
            info["tangent_quantiles"] = families(menu,table,ai,table["tangent"])
            info["subgroups"] = {label:dict(n=int(mask.sum()), active=int((local[mask,2]>tie).sum()),
                      independent=float(local[mask,1].sum()), shared=float(local[mask,2].sum()),
                      conflict=int((local[mask,3]>tie).sum())) for label,mask in categories.items()}
            best = delta[ai][:,pages[:,None],menu].max(2)
            recover = wrong & ((gap + best[q,p]) > eps)
            enter = outside & (best > required + eps)
            info.update(repairs=int(recover.sum()), repair_questions=int(recover.any(1).sum()),
                        repair_groups=len(set(groups[recover.any(1)])), returns=int(enter.sum()),
                        return_questions=int(enter.any(1).sum()), changed=int((choice>0).sum()))
            actual = refs.copy()
            ids = np.flatnonzero(choice)
            sel = choice[ids]-1
            actual[ids,table["slots"][ids,sel]] = table["vectors"][ids,ai,sel]
            # Never persist a label-informed index. Only the analysis state and scores are retained.
            rechecked = scan(list(queries.values()), torch.from_numpy(actual).cuda().float())
            approx = base + delta[ai][:,pages,choice]
            info["max_error"] = float(abs(approx-rechecked).max())
            assert info["max_error"] < eps
            info["top_differences"] = int(np.any(np.argsort(-approx,kind="stable")[:,:5]!=
                                                np.argsort(-rechecked,kind="stable")[:,:5],1).sum())
            info["joint"] = summarize_one(key, rechecked)
            arrays["choices_"+key] = choice
            arrays["local_"+key] = local
            report[scheme] = info
        lhs,rhs = cfg["primary"]
        metrics["contrasts"][str(angle)] = dict(
            mean=report[lhs]["shared_mean"]-report[rhs]["shared_mean"],
            fixed=interval(weights@(locked[lhs]-locked[rhs])),
            reoptimized=interval(fits[lhs]-fits[rhs]),
            deploy=interval(weights @ aggregate(arrays[f"query_deploy_{lhs}_{ai}"][:,1]-
                                             arrays[f"query_deploy_{rhs}_{ai}"][:,1], groups)))
        print(name, angle, "shared", [report[k]["shared_sum"] for k in (lhs,rhs,"deep")],flush=True)
    np.savez_compressed(out/"results.npz",**arrays)
    metrics["results_sha256"] = digest(out/"results.npz")
    save(out/"summary.json",metrics)


@torch.inference_mode()
def run(out, source, scores):
    setup()
    check(load(source/"sealed.json"))
    check(load(scores/"lock.json")["hashes"])
    cfg = load(CONFIG)
    out.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__), CONFIG, source/"sealed.json", scores/"lock.json",
             Path("src/score_shared_candidates.py")]
    for name in cfg["sources"]:
        key = name if name=="economics" else "shiftproject_test"
        files.extend([scores/name/"summary.json",ROOT/"role-support"/(key+".json"),
                      ROOT/"role-coverage"/(key+".json")])
    record(out/"lock.json",files)
    for name in cfg["sources"]:
        (out/name).mkdir()
        analyze(cfg,name,source/name,scores/name,out/name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("output","source","scores"):
        parser.add_argument(param,type=Path)
    args = parser.parse_args()
    run(args.output,args.source,args.scores)
