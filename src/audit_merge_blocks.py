"""Independent direct-state checks against the compact block computation."""
import argparse
from pathlib import Path
import numpy as np

from .encode_economics import save
from .utils.files import load,digest


def run(source,scored,analysis,out):
    if not __debug__:
        raise RuntimeError("Assertions required")
    out.mkdir(parents=True,exist_ok=False)
    built = load(source/"built.json")
    cfg = built["config"]
    env = load(scored/"metadata.json")
    ref = dict(np.load(scored/"reference.npz"))
    fixed = Path("runs/economics-fixed-128")
    original = np.load(source/"original.npy")
    baseline = np.fromfile(fixed/"ward128/pages.fp16",np.float16).reshape(452,128,128)
    full = np.fromfile(fixed/"full/pages.fp16",np.float16).reshape(452,1024,128)
    data = Path("runs/economics-embeddings")
    with np.load(data/"queries.npz") as bank:
        queries = [bank[q].astype(float) for q in ref["keys"]]
    m = cfg["blocks"]
    eps = cfg["margin_tolerance"]
    assert env["ids"]==list(range(452))
    results = {}
    for name in cfg["profiles"]:
        events = dict(np.load(analysis/name/"events.npz"))
        stored = dict(np.load(analysis/name/"decisions.npz"))
        info = dict(np.load(source/name/"choices.npz"))
        table = np.load(scored/(name+".npz"))["values"]
        utility = np.zeros_like(stored["utility"])
        state_error, gap_error = 0.,0.
        rates,actual_events,returned = [],[],[]
        passed = fixed_pairs = 0
        for i,(question,query) in enumerate(zip(ref["keys"],queries)):
            pos = set(env["labels"][question])
            ward = ref["ward128"][i]
            order = ref["order"][i]
            eligible = [(a,b) for a in order[:5] for b in order[5:] if a in pos and b not in pos]
            fixed_pairs += len(eligible)
            loss = multi = 0.
            for rank,p in enumerate(order):
                slots = info["slots"][p]
                local = np.concatenate([baseline[p,slots],info["extra"][p]]).astype(float)
                outside = (query @ np.delete(baseline[p],slots,axis=0).astype(float).T).max(1)
                # Gather each state's 12 local vectors directly, then compare to 116 unchanged.
                cols = np.arange(2*m)+2*m*((np.arange(1<<m)[:,None] >> (np.arange(2*m)//2))&1)
                dots = query @ local.T
                direct = np.maximum(outside[:,None],dots[:,cols].max(2)).sum(0)
                diff = direct - direct[0]
                state_error = max(state_error,float(abs(table[p,:,i]-ward[p]-diff).max()))
                if eligible:
                    weight = sum(int(a==p)-int(b==p) for a,b in eligible)/len(eligible)
                    utility[p] += weight * diff / len(queries)
                if name==cfg["profiles"][0]:
                    sim = query @ full[p].astype(float).T
                    members = original[p]
                    own = members[sim.argmax(1)]
                    best = sim.max(1)
                    sim[own[:,None]==members[None,:]] = -np.inf
                    second = sim.max(1)
                    peak = (query @ baseline[p].astype(float).T).max(1)
                    loss += np.maximum(best-peak,0).sum()
                    multi += np.maximum(second-peak,0).sum()
                    gap_error = max(gap_error,abs(best.sum()-ref["full"][i,p]),abs(peak.sum()-ward[p]))
                passed+=len(diff)
            if loss:
                rates.append(multi/loss)
            for j in np.flatnonzero(events["valid"][i]):
                p,r = events["p"][i,j],events["r"][i,j]
                left,right = events["block_masks"]
                margin = table[p,:,i]-ward[r]
                if margin[0]<-eps and max(margin[1<<np.arange(m)])>eps:
                    returned.append([str(question),int(p),int(r)])
                add = margin[left]+margin[right]-margin[0]
                strict = ((margin[0]>eps)&(margin[left]>eps)&(margin[right]>eps)&
                          (add>eps)&(margin[left+right]<-eps))
                assert np.array_equal(strict,events["positive_event"][i,j])
                for k in np.flatnonzero(strict):
                    scores,places,other = [],[],[]
                    local_peaks=[]
                    for mask in [0,left[k],right[k],left[k]+right[k]]:
                        edit = baseline[p].copy()
                        for a,slot in enumerate(info["slots"][p]):
                            if mask & (1<<(a//2)):
                                edit[slot]=info["extra"][p,a]
                        peak = (query @ edit.astype(float).T).max(1)
                        local_peaks.append(peak)
                        s = ward.copy()
                        s[p] = peak.sum()
                        ranks = np.argsort(np.argsort(-s,kind="stable"))+1
                        scores.append(float(s[p]-s[r]))
                        places.append(int(ranks[p]))
                        other.append(int(ranks[r]))
                    jterm = local_peaks[1]+local_peaks[2]-local_peaks[0]-local_peaks[3]
                    tokens = np.flatnonzero(jterm>cfg["token_tolerance"]).tolist()
                    actual_events.append(dict(query=str(question),page=int(p),competitor=int(r),
                          margins=scores,ranks=places,competitor_ranks=other,positive_j_tokens=tokens,
                          in_body=[t in env["tokens"][question]["body"] for t in tokens],
                          backup=float(events["positive_backup"][i,j,k])))
        assert fixed_pairs==1558 and state_error<eps and gap_error<eps
        assert abs(utility-stored["utility"]).max()<1e-6
        active = np.ptp(stored["utility"],axis=1)>1e-12
        greedy_regret = utility.max(1)-utility[np.arange(len(utility)),stored["greedy"]]
        assert greedy_regret.max()<1e-6
        assert np.array_equal(stored["greedy_order"][:,:5],stored["exhaustive_order"][:,:5])
        assert len(returned)==load(analysis/name/"diagnostics.json")["pairs"]["positive"]["any_single"]["pairs"]
        if rates:
            assert abs(np.mean(rates)-load(analysis/name/"diagnostics.json")["ratios"]["all"]["multiple"]["macro"])<1e-6
        results[name]=dict(checked_states=passed,max_delta_error=state_error,baseline_max_error=float(gap_error),
             active_pages=int(active.sum()),max_greedy_regret=float(greedy_regret.max()),
             greedy_mask_differences=int((stored["greedy"]!=stored["exhaustive"]).sum()),
             independently_recomputed_multiple=float(np.mean(rates)) if rates else None,
             strict_events=actual_events,single_repairs=returned)
        print(name,results[name],flush=True)
    files = [Path(__file__),source/"built.json",scored/"scored.json",analysis/"analysis.json"]
    save(out/"audit.json",dict(profiles=results,inputs={str(p):digest(p) for p in files}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["source","scored","analysis","output"]:
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.source,args.scored,args.analysis,args.output)
