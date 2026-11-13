"""Evaluation against hand-labelled gold, using the WGO-Bench protocol so numbers are
comparable with published pipelines: a predicted segment is correct when its temporal IoU
with an unmatched gold segment is >= 0.75.
"""
from __future__ import annotations

Span = tuple[float, float]


def tiou(a: Span, b: Span) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match_segments(pred: list[Span], gold: list[Span], threshold: float = 0.75) -> list[tuple[int, int, float]]:
    """One-to-one matching, best IoU first. Returns (pred_idx, gold_idx, iou)."""
    pairs = sorted(((tiou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gold)), reverse=True)
    used_p, used_g, out = set(), set(), []
    for iou, i, j in pairs:
        if iou < threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        out.append((i, j, iou))
    return out


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "tp": tp, "pred": n_pred, "gold": n_gold}


def segment_f1(pred: list[Span], gold: list[Span], threshold: float = 0.75) -> dict:
    return prf(len(match_segments(pred, gold, threshold)), len(pred), len(gold))


def boundary_f1(pred: list[float], gold: list[float], tol_s: float = 0.5) -> dict:
    used, tp = set(), 0
    for p in sorted(pred):
        best = min(((abs(p - g), j) for j, g in enumerate(gold) if j not in used), default=None)
        if best and best[0] <= tol_s:
            used.add(best[1])
            tp += 1
    return prf(tp, len(pred), len(gold))


def frame_agreement(pred: list[Span], gold: list[Span], fps: float = 30.0) -> tuple[int, int]:
    """Frame-level accuracy without needing matching label text: (frames right, frames scored).

    Each predicted step is paired with the gold step it overlaps most (one to one). A frame is
    right when both say "no step", or when its predicted step is paired with its gold step.
    """
    end = max([e for _, e in pred + gold], default=0.0)
    n = int(round(end * fps))
    if n == 0:
        return 0, 0

    def ids(spans: list[Span]) -> list[int]:
        out = [-1] * n
        for k, (s, e) in enumerate(spans):
            for f in range(max(0, int(round(s * fps))), min(n, int(round(e * fps)))):
                out[f] = k
        return out

    pair = {i: j for i, j, _ in match_segments(pred, gold, threshold=1e-9)}
    p, g = ids(pred), ids(gold)
    right = sum((pf == -1 and gf == -1) or (pf != -1 and pair.get(pf, -2) == gf) for pf, gf in zip(p, g))
    return right, n


def boundary_errors(pred: list[float], gold: list[float], max_s: float = 1.0) -> list[float]:
    """For each gold boundary, the distance in seconds to the nearest predicted one (if within max_s)."""
    return [d for d in (min((abs(p - g) for p in pred), default=None) for g in gold) if d is not None and d <= max_s]


def evaluate(pred: dict[str, list[dict]], gold: dict[str, list[dict]], threshold: float = 0.75,
             fps: float = 30.0) -> dict:
    """pred/gold: clip_id -> [{start_s, end_s, ...}]. Micro-averaged over clips present in gold."""
    tp = n_pred = n_gold = btp = bpred = bgold = 0
    short_tp = short_gold = 0
    f_right = f_total = 0
    errs: list[float] = []
    for cid, g in gold.items():
        gs = [(x["start_s"], x["end_s"]) for x in g]
        ps = [(x["start_s"], x["end_s"]) for x in pred.get(cid, [])]
        m = match_segments(ps, gs, threshold)
        tp, n_pred, n_gold = tp + len(m), n_pred + len(ps), n_gold + len(gs)
        short = {j for j, s in enumerate(gs) if s[1] - s[0] < 2.0}
        short_gold += len(short)
        short_tp += sum(j in short for _, j, _ in m)
        b = boundary_f1(sorted({t for s in ps for t in s}), sorted({t for s in gs for t in s}))
        btp, bpred, bgold = btp + b["tp"], bpred + b["pred"], bgold + b["gold"]
        r, n = frame_agreement(ps, gs, fps)
        f_right, f_total = f_right + r, f_total + n
        errs += boundary_errors(sorted({t for s in ps for t in s}), sorted({t for s in gs for t in s}))
    errs.sort()
    return {
        "clips": len(gold), "tiou_threshold": threshold,
        "segment": prf(tp, n_pred, n_gold),
        "boundary_0.5s": prf(btp, bpred, bgold),
        "short_segment_recall(<2s)": round(short_tp / short_gold, 4) if short_gold else None,
        "frame_accuracy": round(f_right / f_total, 4) if f_total else None,
        "boundary_error_frames": {
            "fps": fps, "matched_gold_boundaries": len(errs),
            "median": round(errs[len(errs) // 2] * fps, 1) if errs else None,
            "p90": round(errs[min(len(errs) - 1, int(0.9 * len(errs)))] * fps, 1) if errs else None,
            "within_3_frames": round(sum(e * fps <= 3 for e in errs) / len(errs), 4) if errs else None,
        },
    }
