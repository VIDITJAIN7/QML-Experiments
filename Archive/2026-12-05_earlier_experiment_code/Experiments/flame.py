"""
utils/flame_defense.py

FLAME: Taming Backdoors in Federated Learning
Reference: Nguyen, Rieger, Chen, Yalame, Mollering, Fereidooni, Marchal, Miettinen,
Mirhoseini, Zeitouni, Koushanfar, Sadeghi, Schneider. USENIX Security 22.

Mirrors the utils/flguardian_defense.py pattern already used in this codebase:
a standalone defense class instantiated once by Server and invoked per-round
from a thin wrapper method in server.py.

IMPORTANT (framework-specific note): in this codebase, c.getDelta() already
returns W_i - G_{t-1} (the client's update relative to the global model it
received this round) -- see Server.train(), where
    delta_vec = utils.net2vec(c.getDelta()).detach()
So FLAME's "e_i = ||W_i - G_{t-1}||" and its cosine-clustering-on-W_i are both
computed DIRECTLY on the delta vectors already available here; there is no
need to separately track/subtract a global-model vector.

Dependencies:
    pip install hdbscan
"""

import logging
import numpy as np
import torch

try:
    import hdbscan
    _HAS_HDBSCAN = True
except ImportError:
    _HAS_HDBSCAN = False


class FlameDefense:
    """
    Usage (mirrors FLGuardianDefense's instantiate-once-then-call-per-round style):

        self.flame_defense = FlameDefense(lamda=1e-3)
        ...
        aggregated_vec = self.flame_defense.aggregate(delta_vecs)

    delta_vecs: list of 1-D torch tensors (client deltas, already flattened
                via utils.net2vec). Returns a single 1-D torch tensor.
    """

    def __init__(self, lamda: float = 1e-3, eps: float = None, delta_dp: float = None,
                 min_samples: int = 1):
        self.lamda = lamda
        self.eps = eps
        self.delta_dp = delta_dp
        self.min_samples = min_samples

        if not _HAS_HDBSCAN:
            logging.warning(
                "[FLAME] hdbscan is not installed (`pip install hdbscan`). "
                "Falling back to FedAvg-only behaviour (no clustering)."
            )

    def aggregate(self, delta_vecs: list[torch.Tensor]) -> torch.Tensor:
        n = len(delta_vecs)
        if n == 0:
            raise ValueError("[FLAME] Received zero client deltas.")

        W = torch.stack(delta_vecs).double()  # (n, d)  == (W_i - G_{t-1})

        # --- (a) Dynamic clustering: HDBSCAN on pairwise cosine distance ---
        if _HAS_HDBSCAN and n >= 3:
            try:
                clusterer = hdbscan.HDBSCAN(
                    metric="cosine",
                    algorithm="generic",
                    min_cluster_size=max(2, n // 2 + 1),
                    min_samples=self.min_samples,
                    allow_single_cluster=True,
                )
                clusterer.fit(W.cpu().numpy())
                labels = clusterer.labels_
                admitted = [i for i in range(n) if labels[i] != -1]
                if len(admitted) == 0:
                    logging.warning("[FLAME] HDBSCAN rejected all clients; "
                                     "falling back to keeping all.")
                    admitted = list(range(n))
            except Exception as e:
                logging.warning(f"[FLAME] HDBSCAN clustering failed ({e}); "
                                 "falling back to keeping all clients.")
                admitted = list(range(n))
        else:
            admitted = list(range(n))

        logging.info(f"[FLAME] Admitted {len(admitted)}/{n} clients after clustering")

        # --- (b) Adaptive clipping: median L2 norm over ALL n deltas ---
        e = torch.norm(W, dim=1)
        S_t = torch.median(e)

        clipped = []
        for i in admitted:
            gamma = min(1.0, (S_t / (e[i] + 1e-12)).item())
            clipped.append(W[i] * gamma)
        G_t = torch.stack(clipped).mean(dim=0)

        # --- (c) Adaptive noising ---
        if self.eps is not None and self.delta_dp is not None:
            lamda_eff = (1.0 / self.eps) * np.sqrt(2.0 * np.log(1.25 / self.delta_dp))
        else:
            lamda_eff = self.lamda

        sigma = lamda_eff * S_t.item()
        noise = torch.randn_like(G_t) * sigma
        G_star = G_t + noise

        logging.info(f"[FLAME] S_t={S_t.item():.6f}, sigma={sigma:.6f}")

        return G_star.to(delta_vecs[0].dtype)