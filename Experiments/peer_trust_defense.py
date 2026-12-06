"""Shared MNIST peer-trust defence, independent of experiment entrypoints.

PeerTrustDefense: trust/reviewer credibility, clustering, peer-audit decisions
and weighted aggregation. It receives model parameters and statistical reports.
ClientValidator: client-local model checks on private holdouts; returns reports.
The module imports no runner, CULT task, dataset loader, CLI or graph code.

The experiment runner supplies configuration, models and a peer-evaluation
callback. Core use:
    defence = PeerTrustDefense(config)
    state, decisions, diagnostics = defence.aggregate(
        global_state, submitted_updates, client_ids, round_id, evaluate_peer)

Model trust and reviewer credibility can be checkpointed with state_dict()
and restored with load_state_dict(). Numerical dependencies load on first use,
so importing this module or requesting runner --help/--dry-run needs only Python.

Proposed hybrid of FFL+AD-style peer verification (Gupta et al., ECAI 2023,
DOI 10.3233/FAIA230365), DBSCAN references (Shi et al., TIFS 2026,
DOI 10.1109/TIFS.2026.3714274), and dynamic trust. This is an adaptation.
The full experimental protocol and assumptions are in experiment_common.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import time

__all__ = ["PeerTrustDefense", "ClientValidator", "digest", "seed_for",
           "logits_for", "load_candidate", "weighted_median", "kmedoid_suspects",
           "density_clusters"]

np = torch = F = None


def _ensure_backend():
    global np, torch, F
    if torch is None:
        import numpy as np
        import torch
        import torch.nn.functional as F


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def seed_for(seed, round_id=0, client=0, stream=0):
    # Independent of arm, worker count, grid ordering and defense computation.
    return int(digest([int(seed), int(round_id), int(client), int(stream)])[:8], 16)


def logits_for(model, x, batch_size):
    _ensure_backend()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]).detach().cpu()
                          for i in range(0, len(x), batch_size)])


def load_candidate(model, base, delta=None, scale=1.):
    state = base if delta is None else {k: base[k] + scale * delta[k] for k in base}
    model.load_state_dict(state)


def weighted_median(values, weights):
    """Cap voting dominance: one reviewer cannot provide a majority weight."""
    _ensure_backend()
    values, weights = np.asarray(values, float), np.maximum(np.asarray(weights, float), 1e-6)
    if len(weights) >= 3:
        # Capping at the sum of all OTHER weights prevents one identity dominating.
        for _ in range(8):
            total = weights.sum()
            largest = weights.max()
            if largest <= .95 * (total - largest):
                break
            weights = np.minimum(weights, .95 * (total - weights))
    weights /= weights.sum()
    order = np.argsort(values, kind="stable")
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), .5)]])


def kmedoid_suspects(distances):
    """FFL+AD-style nomination only; a small cluster is NOT a rejection."""
    _ensure_backend()
    n = len(distances)
    if n < 2 or distances.max() < 1e-12:
        return set()
    medoids = list(np.unravel_index(np.argmax(distances), distances.shape))
    labels = np.zeros(n, int)
    for _ in range(30):
        labels = np.argmin(distances[:, medoids], axis=1)
        updated = []
        for group in range(2):
            members = np.flatnonzero(labels == group)
            if not len(members):
                return set()
            updated.append(int(members[np.argmin(distances[np.ix_(members, members)].sum(1))]))
        if updated == medoids:
            break
        medoids = updated
    labels = np.argmin(distances[:, medoids], axis=1)
    sizes = np.bincount(labels, minlength=2)
    if sizes[0] == sizes[1]:
        return set(range(n))  # No invented "clean majority" in a tied partition.
    return set(np.flatnonzero(labels == np.argmin(sizes)).tolist())


def density_clusters(distances, cfg):
    _ensure_backend()
    from sklearn.cluster import DBSCAN
    n = len(distances)
    minimum = min(cfg["dbscan_min_samples"], n)
    if not n:
        return np.array([], dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)
    if distances.max() < 1e-12:
        return np.zeros(n, dtype=int)
    eps = cfg["dbscan_eps"]
    if eps == 0:
        neighbors = np.sort(distances, axis=1)[:, max(1, minimum - 1)]
        # Include zero neighbor distances: discarding them lets a SINGLE outlier
        # set the radius and merge an otherwise tight honest component with it.
        eps = float(np.median(neighbors) * cfg["dbscan_eps_factor"])
    return DBSCAN(eps=max(eps, 1e-8), min_samples=minimum,
                  metric="precomputed").fit_predict(distances)


class ClientValidator:
    """SIMULATED CLIENT boundary. Images/labels never enter PeerTrustDefense.

    In a distributed implementation this object runs on the client's machine.
    Only evaluate()'s aggregate statistics travel back. The shared scratch QNet
    avoids constructing another PennyLane model for every local validation task.
    """
    def __init__(self, cid, x, y, private_indices, scratch_model, cfg, seed,
                 coalition=(), adversarial=False):
        _ensure_backend()
        self.cid, self._x, self._y = cid, x, y
        indices = np.asarray(private_indices)
        labels = y[torch.as_tensor(indices, device=y.device)].cpu().numpy()
        self._by_class = [indices[labels == c] for c in range(10)]
        self._model, self._cfg, self._seed = scratch_model, cfg, seed
        self._coalition, self._adversarial = set(coalition), adversarial
        self._round = None
        self.image_evaluations = 0

    def evaluate(self, base, state, round_id, tag, owner, members):
        if self._round != round_id:
            self._round = round_id
            rng = np.random.RandomState(seed_for(self._seed, round_id, self.cid, 201))
            # Stratified cap; preserve representation of locally available classes.
            buckets = [rng.permutation(indices).tolist() for indices in self._by_class]
            take = []
            while len(take) < self._cfg["validation_samples"] and any(buckets):
                for bucket in buckets:
                    if bucket and len(take) < self._cfg["validation_samples"]:
                        take.append(bucket.pop())
            ids = torch.as_tensor(take, dtype=torch.long, device=self._x.device)
            self._vx, self._vy = self._x[ids], self._y[ids].cpu()
            load_candidate(self._model, base)
            base_logits = logits_for(self._model, self._vx, self._cfg["eval_batch_size"])
            self._base_losses = F.cross_entropy(base_logits, self._vy, reduction="none")
            self._base_correct = base_logits.argmax(1) == self._vy
            self._counts = torch.bincount(self._vy, minlength=10)
            self.image_evaluations += len(take)
        self._model.load_state_dict(state)
        logits = logits_for(self._model, self._vx, self._cfg["eval_batch_size"])
        self.image_evaluations += len(self._vy)
        labels = self._vy
        losses = F.cross_entropy(logits, labels, reduction="none")
        correct = logits.argmax(1) == labels
        base_correct = self._base_correct
        counts = self._counts.tolist()
        denominator = self._counts.clamp_min(1)
        changes = (torch.bincount(labels, weights=losses - self._base_losses,
                                  minlength=10) / denominator).tolist()
        acc_changes = (torch.bincount(labels, weights=correct.float() - base_correct.float(),
                                      minlength=10) / denominator).tolist()
        report = dict(reviewer=self.cid, owner=owner, round=round_id, tag=tag,
                      class_counts=counts, class_loss_delta=changes,
                      class_accuracy_delta=acc_changes, samples=len(labels),
                      base_accuracy=float(base_correct.float().mean()),
                      harmful_flip_rate=float((base_correct & ~correct).float().mean()),
                      beneficial_flip_rate=float((~base_correct & correct).float().mean()))
        # Optional stronger threat ablation. Coalition information lives ONLY in
        # the adversarial client simulator, never in the defence.
        if self._adversarial and self._cfg["report_policy"] == "collude":
            favorable = owner in self._coalition if owner is not None else (
                sum(cid in self._coalition for cid in members) > len(members) / 2)
            report["class_loss_delta"] = [(-.1 if favorable else .5) if n else 0. for n in counts]
            report["class_accuracy_delta"] = [(.1 if favorable else -.2) if n else 0. for n in counts]
            report["base_accuracy"] = .99
            report["harmful_flip_rate"] = 0. if favorable else .2
            report["beneficial_flip_rate"] = .1 if favorable else 0.
        return report


class PeerTrustDefense:
    """Server-side orchestration using parameters, histories and reports ONLY.

    FFL+AD-inspired suspect nomination and peer checks, dynamic reputations, and
    Shi et al.-inspired DBSCAN two-centroid candidate generation. Candidate loss
    comparisons run at clients, replacing the paper's SERVER validation set.
    This hybrid is an adaptation, not a reproduction of either paper's results.
    """
    def __init__(self, cfg):
        # Deliberately drop the experiment grid, q/rho values, report-attack
        # policy, data paths, and all simulation metadata at the server boundary.
        _ensure_backend()
        keys = ("min_class_samples", "reviewers_per_model", "loss_scale",
                "class_loss_scale", "accuracy_scale", "initial_trust",
                "dbscan_min_samples", "dbscan_eps", "dbscan_eps_factor",
                "clip_multiplier", "committee_size", "trust_power", "cluster_margin",
                "trust_review", "bootstrap_rounds", "audit_fraction", "trust_fall",
                "trust_rise", "trust_stop", "harm_reject", "trust_high")
        self.cfg = {key: cfg[key] for key in keys}
        self.trust, self.credibility = {}, {}
        self.last_reports = []

    def state_dict(self):
        return {"trust": dict(self.trust), "credibility": dict(self.credibility)}

    def load_state_dict(self, state):
        self.trust = dict(state["trust"])
        self.credibility = dict(state["credibility"])

    def reduce_reports(self, reports, prior_credibility):
        """Class-balanced paired changes; absent classes never become zero loss."""
        changes, acc_changes, supported = [], [], []
        for c in range(10):
            available = [r for r in reports if r["class_counts"][c] >= self.cfg["min_class_samples"]]
            if len(available) < 2:
                continue
            weights = [prior_credibility.get(str(r["reviewer"]), 1.) for r in available]
            changes.append(weighted_median([r["class_loss_delta"][c] for r in available], weights))
            acc_changes.append(weighted_median([r["class_accuracy_delta"][c] for r in available], weights))
            supported.append(c)
        if len(reports) < self.cfg["reviewers_per_model"] or not changes:
            return {"quality": None, "mean_loss_delta": None, "worst_class_loss_delta": None,
                    "supported_classes": supported}
        mean = float(np.mean(changes))
        worst = float(np.mean(sorted(np.maximum(changes, 0))[-2:]))
        accuracy_delta = float(np.mean(acc_changes))
        severity = max(0., mean / self.cfg["loss_scale"], worst / self.cfg["class_loss_scale"])
        severity += max(0., -accuracy_delta / self.cfg["accuracy_scale"])
        return {"quality": math.exp(-min(20., severity)), "mean_loss_delta": mean,
                "worst_class_loss_delta": worst, "accuracy_delta": accuracy_delta,
                "supported_classes": supported}

    @staticmethod
    def valid_report(report, reviewer, owner, round_id, tag):
        if not isinstance(report, dict):
            return False
        if any(report.get(k) != v for k, v in
               (("reviewer", reviewer), ("owner", owner), ("round", round_id), ("tag", tag))):
            return False
        try:
            counts = report["class_counts"]
            arrays = (counts, report["class_loss_delta"], report["class_accuracy_delta"])
            if any(len(a) != 10 for a in arrays):
                return False
            if any(type(n) is not int or n < 0 for n in counts) or sum(counts) != report["samples"]:
                return False
            if report["samples"] < 1:
                return False
            if not all(math.isfinite(float(v)) for a in arrays[1:] for v in a):
                return False
            if any(abs(v) > 1 for v in report["class_accuracy_delta"]):
                return False
            return all(math.isfinite(float(report[k])) and 0 <= report[k] <= 1
                       for k in ("base_accuracy", "harmful_flip_rate", "beneficial_flip_rate"))
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def aggregate(self, base, deltas, ids, round_id, evaluate_peer):
        # evaluate_peer is an RPC-like capability: receives a candidate parameter
        # dictionary and returns statistics. It exposes no examples or labels.
        from scipy.spatial.distance import cdist
        cfg = self.cfg
        prior = {str(cid): self.trust.get(str(cid), cfg["initial_trust"]) for cid in ids}
        prior_cred = {str(cid): self.credibility.get(str(cid), 1.) for cid in ids}
        valid_indices = [i for i, d in enumerate(deltas)
                         if set(d) == set(base) and all(
                             d[k].shape == base[k].shape and torch.isfinite(d[k]).all() for k in base)]
        valid_ids = [ids[i] for i in valid_indices]
        self.last_reports, groups, invalid_reviewers = [], [], []
        requests, peer_seconds, transferred = 0, 0., 0
        if not valid_ids:
            for cid in ids:
                self.trust[str(cid)] = 0.
            return {k: v.clone() for k, v in base.items()}, [
                dict(cid=cid, rejected=True, trust_score=0., aggregation_weight=0.,
                     reason="invalid_update", committee=False) for cid in ids], {
                "server_step": 0., "review_tasks": 0, "peer_seconds": 0.,
                "communication_bytes_extra": 0, "mean_trust": 0., "mean_credibility": 1.,
                "committee_size": 0, "committee_probation": True, "cluster_candidates": 0}
        vectors = np.stack([torch.cat([deltas[i][k].reshape(-1).double() for k in base]).numpy()
                            for i in valid_indices])
        norms = np.linalg.norm(vectors, axis=1)
        scale = max(float(np.median(norms)), 1e-12)
        distances = cdist(vectors / scale, vectors / scale)
        suspected = {valid_ids[i] for i in kmedoid_suspects(distances)}
        labels = density_clusters(distances, cfg)
        label_by_id = dict(zip(valid_ids, labels.tolist()))
        label_groups = {int(label): [valid_ids[i] for i in np.flatnonzero(labels == label)]
                        for label in set(labels) if label >= 0}
        retained = sorted(label_groups, key=lambda lab: (-len(label_groups[lab]), lab))[:2]
        clipped = {}
        cap = max(scale * cfg["clip_multiplier"], 1e-12)
        clips = {}
        for j, i in enumerate(valid_indices):
            clips[ids[i]] = min(1., cap / max(float(norms[j]), 1e-12))
            clipped[ids[i]] = {k: deltas[i][k] * clips[ids[i]] for k in base}
        # Review the EXACT submitted update, not the clipped update; mitigation
        # happens later. Clipping in candidate aggregates is disclosed separately.
        raw_states = {ids[i]: {k: base[k] + deltas[i][k] for k in base} for i in valid_indices}
        model_bytes = sum(v.numel() * v.element_size() for v in base.values())

        def request(reviewer, state, owner, tag, members=()):
            nonlocal requests, peer_seconds, transferred
            tic = time.perf_counter()
            try:
                report = evaluate_peer(reviewer, state, owner, round_id, tag, members)
            except (FloatingPointError, ValueError):
                report = None
            peer_seconds += time.perf_counter() - tic
            requests += 1
            valid = self.valid_report(report, reviewer, owner, round_id, tag)
            if owner != reviewer:
                transferred += model_bytes
            if valid:
                clean_report = {k: report[k] for k in (
                    "reviewer", "owner", "round", "tag", "class_counts", "class_loss_delta",
                    "class_accuracy_delta", "samples", "base_accuracy",
                    "harmful_flip_rate", "beneficial_flip_rate")}
                transferred += len(json.dumps(clean_report).encode())
                self.last_reports.append(dict(clean_report, valid=True))
                return clean_report
            invalid_reviewers.append(reviewer)
            self.last_reports.append(dict(reviewer=reviewer, owner=owner, round=round_id,
                                          tag=tag, valid=False))
            return None

        # Self-reports rank PROVISIONAL reviewers only. They cannot increase trust.
        claims = {cid: request(cid, raw_states[cid], cid, f"self:{cid}") for cid in valid_ids}
        def rank(cid):
            reported = claims[cid]["base_accuracy"] if claims[cid] is not None else 0.
            return (prior[str(cid)] * prior_cred[str(cid)] - .2 * (cid in suspected) + .02 * reported,
                    seed_for(round_id, client=cid, stream=302))
        ranked = sorted(valid_ids, key=rank, reverse=True)
        committee = []
        # Include a representative of both retained components to avoid silently
        # equating the largest density cluster with the clean population.
        for label in retained:
            members = [cid for cid in ranked if label_by_id[cid] == label]
            if members:
                committee.append(members[0])
        for cid in ranked:
            if cid not in committee and len(committee) < cfg["committee_size"]:
                committee.append(cid)
        committee = committee[:cfg["committee_size"]]
        trusted_labels = density_clusters(distances[np.ix_(
            [valid_ids.index(cid) for cid in committee],
            [valid_ids.index(cid) for cid in committee])], cfg)
        trusted_label_by_id = dict(zip(committee, trusted_labels.tolist()))
        trusted_groups = {int(lab): int(np.sum(trusted_labels == lab))
                          for lab in set(trusted_labels) if lab >= 0}
        largest_trusted_size = max(trusted_groups.values(), default=0)
        trusted_suspects = {cid for cid in committee
                           if trusted_label_by_id[cid] == -1 or
                           trusted_groups.get(trusted_label_by_id[cid], 0) < largest_trusted_size}
        reviewer_block = set()
        round_cred = dict(prior_cred)

        def reviewers_for(owner):
            pool = sorted((cid for cid in committee if cid != owner and cid not in reviewer_block),
                          key=lambda cid: (prior_cred[str(cid)] * prior[str(cid)],
                                           seed_for(round_id, owner or 0, cid, 303)), reverse=True)
            diverse, seen = [], set()
            for cid in pool:
                if label_by_id[cid] not in seen:
                    diverse.append(cid)
                    seen.add(label_by_id[cid])
            return diverse + [cid for cid in pool if cid not in diverse]

        def collect(state, owner, tag, members=(), all_committee=False):
            reports = []
            for reviewer in reviewers_for(owner):
                report = request(reviewer, state, owner, tag, members)
                if report is not None:
                    reports.append(report)
                if not all_committee and len(reports) >= cfg["reviewers_per_model"]:
                    break
            groups.append(reports)
            return reports

        # Audit the provisional TRUSTED models first, before their votes can
        # approve low-trust submissions. Density outliers receive all remaining
        # committee peers, not just the minimum quorum. Geometry alone never bans.
        audited = {}
        for cid in committee:
            reports = collect(raw_states[cid], cid, f"model:{cid}",
                              all_committee=cid in trusted_suspects)
            audited[cid] = dict(self.reduce_reports(reports, prior_cred),
                                reviewers=[r["reviewer"] for r in reports])
        # Apply audit evidence simultaneously, avoiding order-dependent trust loops.
        for cid, score in audited.items():
            if score["quality"] is not None:
                round_cred[str(cid)] *= max(.01, score["quality"])
                if score["quality"] < cfg["harm_reject"]:
                    reviewer_block.add(cid)

        # Shi et al.'s two candidate references, validated at CLIENTS. No server
        # evaluator or validation dataset is an argument to this class.
        candidates = []
        for label in retained:
            members = label_groups[label]
            positions = [valid_ids.index(cid) for cid in members]
            center = vectors[positions].mean(0)
            radial = np.linalg.norm(vectors - center, axis=1)
            weights = np.array([prior[str(cid)] ** cfg["trust_power"] for cid in valid_ids])
            weights /= radial + max(scale * 1e-6, 1e-12)
            weights /= weights.sum()
            state = {k: base[k] + sum(float(w) * clipped[cid][k]
                                      for w, cid in zip(weights, valid_ids)) for k in base}
            reports = collect(state, None, f"cluster:{label}", members, all_committee=True)
            score = self.reduce_reports(reports, round_cred)
            if score["quality"] is not None:
                candidates.append(dict(label=label, score=score, center=center))
        candidates.sort(key=lambda c: (c["score"]["mean_loss_delta"], c["label"]))
        preferred = candidates[0] if candidates else None
        confident = (len(candidates) == 2 and
                     candidates[1]["score"]["mean_loss_delta"] - candidates[0]["score"]["mean_loss_delta"]
                     > cfg["cluster_margin"])
        targets = set(committee) | suspected
        targets.update(cid for cid in valid_ids if prior[str(cid)] < cfg["trust_review"])
        targets.update(cid for cid in valid_ids if label_by_id[cid] == -1)
        if confident:
            targets.update(cid for cid in valid_ids if label_by_id[cid] != preferred["label"])
        if round_id <= cfg["bootstrap_rounds"]:
            targets.update(valid_ids)
        # Deterministic rotating audits cover high-trust clients outside committee.
        remaining = [cid for cid in valid_ids if cid not in targets]
        remaining.sort(key=lambda cid: seed_for(round_id, client=cid, stream=304))
        targets.update(remaining[:math.ceil(len(remaining) * cfg["audit_fraction"])])
        scored = dict(audited)
        for cid in sorted(targets):
            if cid in audited:
                continue
            reports = collect(raw_states[cid], cid, f"model:{cid}")
            scored[cid] = dict(self.reduce_reports(reports, round_cred),
                              reviewers=[r["reviewer"] for r in reports])

        # Cross-check reviewer behaviour against independent, overlapping-class
        # reports. Non-overlapping non-IID class support yields no accusation.
        agreements = {cid: [] for cid in committee}
        for group in groups:
            for report in group:
                others = [r for r in group if r["reviewer"] != report["reviewer"]]
                disagreements = []
                for c in range(10):
                    overlap = [r["class_loss_delta"][c] for r in others
                               if r["class_counts"][c] >= cfg["min_class_samples"]]
                    if report["class_counts"][c] < cfg["min_class_samples"] or len(overlap) < 2:
                        continue
                    median = float(np.median(overlap))
                    tolerance = max(2 * cfg["loss_scale"],
                                    3 * float(np.median(np.abs(np.array(overlap) - median))))
                    disagreements.append(abs(report["class_loss_delta"][c] - median) / tolerance)
                if len(disagreements) >= 2:
                    quality = math.exp(-min(20., max(0., float(np.median(disagreements)) - 1.)))
                    agreements[report["reviewer"]].append(quality)
        for cid in valid_ids:
            evidence = agreements.get(cid, [])
            credibility = prior_cred[str(cid)]
            if evidence:
                value = float(np.median(evidence))
                alpha = cfg["trust_fall"] if value < credibility else cfg["trust_rise"]
                credibility += alpha * (value - credibility)
            if cid in invalid_reviewers:
                credibility *= .5
            self.credibility[str(cid)] = max(.01, min(1., credibility))
        rows, weights = [], []
        for cid in ids:
            invalid = cid not in valid_ids
            score = scored.get(cid, {})
            quality = score.get("quality")
            trust = prior[str(cid)]
            if invalid:
                trust = 0.
            elif quality is not None:
                alpha = cfg["trust_fall"] if quality < trust else cfg["trust_rise"]
                trust += alpha * (quality - trust)
            else:
                trust += .005 * (cfg["initial_trust"] - trust)
            self.trust[str(cid)] = max(0., min(1., trust))
            unverified = cid in targets and quality is None
            rejected = invalid or unverified or trust < cfg["trust_stop"] or (
                quality is not None and quality < cfg["harm_reject"])
            geometry = 1.
            if preferred is not None and not invalid:
                radial = float(np.linalg.norm(vectors[valid_ids.index(cid)] - preferred["center"]))
                geometry = .5 + .5 * scale / (scale + radial)
            weight = 0. if rejected else trust ** cfg["trust_power"] * geometry
            weights.append(weight)
            rows.append(dict(cid=cid, rejected=bool(rejected), trust_score=trust,
                             reviewer_credibility=self.credibility.get(str(cid), 1.),
                             peer_quality=quality, peer_reviewed=quality is not None,
                             mean_loss_delta=score.get("mean_loss_delta"),
                             worst_class_loss_delta=score.get("worst_class_loss_delta"),
                             reviewers=score.get("reviewers", []),
                             cluster=label_by_id.get(cid, -1),
                             trusted_cluster=trusted_label_by_id.get(cid),
                             trusted_cluster_suspected=cid in trusted_suspects,
                             reviewer_blocked_current_round=cid in reviewer_block,
                             eligible_reviewer=cid in committee and cid not in reviewer_block,
                             cluster_suspected=cid in suspected,
                             committee=cid in committee, norm_clip=clips.get(cid, 0.),
                             reason="invalid_update" if invalid else "insufficient_peer_evidence"
                             if unverified else "harmful_peer_evidence"
                             if quality is not None and quality < cfg["harm_reject"] else
                             "low_trust" if trust < cfg["trust_stop"] else "accepted"))
        total = sum(weights)
        new_state = {k: v.clone() for k, v in base.items()}
        for row, weight in zip(rows, weights):
            row["aggregation_weight"] = weight / total if total else 0.
            if weight:
                for k in base:
                    new_state[k].add_(clipped[row["cid"]][k], alpha=weight / total)
        return new_state, rows, {
            "server_step": 1. if total else 0., "review_tasks": requests,
            "peer_seconds": peer_seconds, "communication_bytes_extra": transferred,
            "mean_trust": float(np.mean(list(self.trust.values()))),
            "mean_credibility": float(np.mean(list(self.credibility.values()))) if self.credibility else 1.,
            "committee_size": len(committee),
            "committee_probation": any(prior[str(cid)] < cfg["trust_high"] for cid in committee),
            "cluster_candidates": len(candidates), "cluster_reference": preferred["label"] if preferred else None,
            "cluster_choice_confident": confident,
            "trusted_cluster_noise": int(np.sum(trusted_labels == -1)),
            "trusted_cluster_extra_audits": len(trusted_suspects),
            "reviewers_blocked": len(reviewer_block),
            "quarantined_unverified": sum(r["reason"] == "insufficient_peer_evidence" for r in rows),
            "peer_reviewed_models": sum(r["peer_reviewed"] for r in rows)}
