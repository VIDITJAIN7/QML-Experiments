"""
utils/feddlad_defense.py

FedDLAD: A Federated Learning Dual-Layer Anomaly Detection Framework for
Enhancing Resilience Against Backdoor Attacks
Reference: Ding, Yang, Huang. IJCAI-25, pp. 5021-5029.

Mirrors the utils/flguardian_defense.py pattern already used in this codebase:
a standalone defense class instantiated once by Server and invoked per-round
from a thin wrapper method in server.py.

IMPORTANT (framework-specific note): the original paper runs its COF split on
raw client model PARAMETERS and its IQR/Pardon steps on client UPDATES. In
this codebase, c.getDelta() already returns W_i - G_{t-1} (see
utils/flame_defense.py docstring for the same point) -- i.e. there is no
separate "parameters" vs "updates" distinction available at the Server level,
only deltas. We therefore run ALL FOUR steps (COF split, IQR flip, Pardon,
final aggregation) on the delta vectors directly. This is the natural
adaptation given this framework's client representation, but note it if you
ever cross-check against the official github.com/dingbinb/FedDLAD code, which
may assume access to raw parameters for step 1.

Dependencies:
    pip install pyod          # for COF (Connectivity-Based Outlier Factor)
    # falls back to a manual COF implementation if pyod is unavailable
"""

import logging
import numpy as np
import torch

try:
    from pyod.models.cof import COF as _PyODCOF
    _HAS_PYOD = True
except ImportError:
    _HAS_PYOD = False


def _cosine_distance_matrix(vectors: torch.Tensor) -> np.ndarray:
    v = vectors.double()
    norm = v / (v.norm(dim=1, keepdim=True) + 1e-12)
    sim = norm @ norm.T
    dist = (1.0 - sim).clamp(min=0.0)
    return dist.cpu().numpy()


def _manual_cof(dist_matrix: np.ndarray, n_neighbors: int = 5) -> np.ndarray:
    """Fallback COF approximation if pyod isn't installed. See module docstring
    in the standalone reference implementation for details; adequate for the
    small client counts (K~10-20) used in CULT's experiments."""
    k = dist_matrix.shape[0]
    n_neighbors = min(n_neighbors, k - 1)
    scores = np.zeros(k)
    for i in range(k):
        neighbor_idx = np.argsort(dist_matrix[i])[1:n_neighbors + 1]
        sub = dist_matrix[np.ix_(neighbor_idx, neighbor_idx)]
        visited = [0]
        remaining = list(range(1, len(neighbor_idx)))
        chain_len = 0.0
        cur = 0
        while remaining:
            nxt = min(remaining, key=lambda j: sub[cur, j])
            chain_len += sub[cur, nxt]
            cur = nxt
            visited.append(nxt)
            remaining.remove(nxt)
        ac_dist_i = (chain_len + dist_matrix[i, neighbor_idx].sum()) / max(n_neighbors, 1)

        neighbor_ac = []
        for nb in neighbor_idx:
            nb_neighbors = np.argsort(dist_matrix[nb])[1:n_neighbors + 1]
            neighbor_ac.append(dist_matrix[nb, nb_neighbors].mean())
        avg_neighbor_ac = np.mean(neighbor_ac) if neighbor_ac else 1e-12

        scores[i] = ac_dist_i / (avg_neighbor_ac + 1e-12)
    return scores


class FedDLADDefense:
    """
    Usage (mirrors FLGuardianDefense's instantiate-once-then-call-per-round style):

        self.feddlad_defense = FedDLADDefense(contamination=0.2)
        ...
        aggregated_vec = self.feddlad_defense.aggregate(delta_vecs)

    delta_vecs: list of 1-D torch tensors (client deltas, already flattened
                via utils.net2vec). Returns a single 1-D torch tensor.
    """

    def __init__(self, contamination: float = 0.3, mu: float = 1.5,
                 pardon_top_n: int = 5, cof_neighbors: int = 5):
        """
        contamination: expected malicious fraction (tune/sweep -- see module
            docstring; the paper's main text does not give an explicit COF
            threshold, so this exposes it as a hyperparameter analogous to
            the malicious-fraction prior in an outlier detector).
        mu: IQR sensitivity multiplier (Eq. 5-7 in the paper).
        pardon_top_n: n in "Top-n" untrusted clients considered for pardoning.
        cof_neighbors: k-nearest-neighbours parameter for COF.
        """
        self.contamination = contamination
        self.mu = mu
        self.pardon_top_n = pardon_top_n
        self.cof_neighbors = cof_neighbors

        if not _HAS_PYOD:
            logging.warning(
                "[FedDLAD] pyod is not installed (`pip install pyod`). "
                "Using manual COF fallback implementation."
            )

    def _cof_split(self, updates: torch.Tensor):
        n = updates.shape[0]
        dist_matrix = _cosine_distance_matrix(updates)

        if _HAS_PYOD:
            clf = _PyODCOF(n_neighbors=min(self.cof_neighbors, n - 1),
                            contamination=self.contamination)
            clf.fit(dist_matrix)
            scores = clf.decision_scores_
        else:
            scores = _manual_cof(dist_matrix, n_neighbors=self.cof_neighbors)

        n_untrusted = max(1, int(round(self.contamination * n)))
        order = np.argsort(scores)  # ascending: most-normal first
        trusted_idx = order[:n - n_untrusted].tolist()
        untrusted_idx = order[n - n_untrusted:].tolist()
        return trusted_idx, untrusted_idx

    def _iqr_flip(self, updates: torch.Tensor) -> torch.Tensor:
        u = updates.clone().double()
        q1 = torch.quantile(u, 0.25, dim=0)
        q3 = torch.quantile(u, 0.75, dim=0)
        iqr = q3 - q1
        lower = q1 - self.mu * iqr
        upper = q3 + self.mu * iqr
        mask_outside = (u < lower) | (u > upper)
        u[mask_outside] = -u[mask_outside]
        return u

    def aggregate(self, delta_vecs: list[torch.Tensor]) -> torch.Tensor:
        n = len(delta_vecs)
        if n == 0:
            raise ValueError("[FedDLAD] Received zero client deltas.")

        updates = torch.stack(delta_vecs).double()  # (n, d)

        # --- Step 1: COF-based split ---
        trusted_idx, untrusted_idx = self._cof_split(updates)
        logging.info(f"[FedDLAD] trusted={len(trusted_idx)}, "
                      f"untrusted={len(untrusted_idx)} (of {n})")

        # --- Step 2: IQR-based flip, computed jointly across all n ---
        corrected = self._iqr_flip(updates)

        trusted_updates = corrected[trusted_idx] if trusted_idx else corrected[:0]
        untrusted_updates = corrected[untrusted_idx] if untrusted_idx else corrected[:0]

        # --- Reference update: mean over IQR-corrected trusted group ---
        if trusted_updates.shape[0] == 0:
            logging.warning("[FedDLAD] Trusted group empty; falling back to "
                             "mean of all corrected updates.")
            phi = corrected.mean(dim=0)
            k1 = 0
        else:
            phi = trusted_updates.mean(dim=0)
            k1 = trusted_updates.shape[0]

        # --- Step 3: Pardon mechanism ---
        if untrusted_updates.shape[0] == 0 or k1 == 0:
            omega = phi
        else:
            phi_norm = phi / (phi.norm() + 1e-12)
            u_norm = untrusted_updates / (untrusted_updates.norm(dim=1, keepdim=True) + 1e-12)
            cos_sims = u_norm @ phi_norm

            positive_mask = cos_sims > 0
            if positive_mask.sum().item() == 0:
                omega = phi
            else:
                pos_scores = cos_sims[positive_mask]
                pos_updates = untrusted_updates[positive_mask]
                n_take = min(self.pardon_top_n, pos_scores.numel())
                top_scores, top_local_idx = torch.topk(pos_scores, n_take)
                top_updates = pos_updates[top_local_idx]

                pardoned = (top_updates * top_scores.unsqueeze(1)).sum(dim=0) \
                           / top_scores.sum()

                w1, w2 = k1, n_take
                omega = (w1 / (w1 + w2)) * phi + (w2 / (w1 + w2)) * pardoned
                logging.info(f"[FedDLAD] Pardoned {n_take} client(s); "
                             f"w1={w1}, w2={w2}")

        return omega.to(delta_vecs[0].dtype)