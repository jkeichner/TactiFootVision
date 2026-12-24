"""Unsupervised team classification: embed crops, reduce, cluster with k-means."""

import logging
from collections.abc import Sequence
from functools import cache
from itertools import combinations
from typing import Any, Self

import numpy as np

from tactifoot_vision.enums import EmbedderType, Reducer
from tactifoot_vision.teams.embedders import EMBEDDERS, Embedder

logger = logging.getLogger(__name__)

# Below this many crops UMAP fails or returns unstable layouts; cluster directly.
MIN_UMAP_SAMPLES = 30
# From this many crops on (and more than teams) k-means gets a spare cluster; among
# fewer it would hold a crop or two of a team.
MIN_SPARE_SAMPLES = 30
# With only a few numbers per crop (mean colour) the halves of one kit share as few
# neighbours as two kits do, so nothing tells a halved team from a spare cluster. The
# package's embedders give 512 and more.
MIN_SPARE_DIMS = 16
# Two clusters are one kit when at least this share of the neighbours their crops would
# have in each other, were the crops mixed at random, are there. Pairs of teams mostly
# measured under 0.1. Halves of one team mostly measured 0.2 to 0.4 on broadcast clips, but
# down to 0.05 on panoramas where a kit looks different in sun and shade.
ONE_KIT_LINKS = 0.15
LINK_NEIGHBORS = 15


class TeamClassifier:
    """Splits player crops into ``n_teams`` teams without labels.

    Crops are embedded (``"siglip"``, ``"resnet"`` or any :class:`Embedder`),
    optionally reduced with UMAP, and clustered with k-means. From
    ``MIN_SPARE_SAMPLES`` crops on (and for embeddings of at least
    ``MIN_SPARE_DIMS`` numbers) there is one cluster more than teams, for
    people of neither team (staff, or referees and goalkeepers a detector calls
    players), who otherwise can claim a team's cluster and leave both teams in
    the other. Two clusters are then joined into one team: the smallest and the
    one nearest it, or two of the others when they are one kit, many crops of
    each having their nearest neighbours in the other (few players of a team
    in view, and k-means halved the other team). Team numbers are
    deterministic for the same data and ``seed``: the two largest teams are
    0 and 1 (ordered by the first coordinate of their largest cluster's centre), further
    teams follow by size.

    >>> classifier = TeamClassifier("siglip").fit(player_crops)
    >>> teams = classifier.predict(crops)

    Args:
        embedder: registry name or an :class:`Embedder` instance.
        n_teams: number of teams.
        reducer: ``"umap"`` or ``None`` (cluster the raw embeddings). ``None``
            can save several seconds on a process's first fit, but on 49
            SoccerNet clips it put 1 to 3% fewer tracks into the right team
            (``docs/ARCHITECTURE.md``).
        umap_components, umap_neighbors, umap_min_dist: UMAP settings.
        seed: random state of UMAP, k-means and the fit subsample.
        max_fit_samples: fit on at most this many embeddings (a seeded random
            subset), which keeps UMAP fast on full matches; ``None`` uses all.
            At least ``n_teams``.
        device: torch device for an embedder created by name.
        **embedder_options: passed to an embedder created by name, e.g.
            ``color_hist_bins=0`` for SigLIP without
            colour histograms.
    """

    def __init__(
        self,
        embedder: EmbedderType | str | Embedder = EmbedderType.SIGLIP,
        n_teams: int = 2,
        reducer: Reducer | str | None = Reducer.UMAP,
        umap_components: int = 3,
        umap_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        seed: int = 0,
        max_fit_samples: int | None = 5000,
        device: str | None = None,
        **embedder_options: Any,
    ) -> None:
        if n_teams < 2:
            raise ValueError("n_teams must be >= 2")
        if reducer is not None:
            reducer = Reducer.parse(reducer, "reducer")
        if max_fit_samples is not None and max_fit_samples < n_teams:
            raise ValueError(
                f"max_fit_samples={max_fit_samples} cannot fit n_teams={n_teams} "
                "clusters; use at least n_teams, or None for all embeddings"
            )
        if isinstance(embedder, str):
            embedder = EMBEDDERS.create(embedder, device=device, **embedder_options)
        elif embedder_options or device is not None:
            raise ValueError(
                "device and embedder options only apply to an embedder given by name"
            )
        self.embedder: Embedder = embedder
        self.n_teams = n_teams
        self.reducer = reducer
        self.umap_components = umap_components
        self.umap_neighbors = umap_neighbors
        self.umap_min_dist = umap_min_dist
        self.seed = seed
        self.max_fit_samples = max_fit_samples
        self._umap: Any = None
        self._kmeans: Any = None
        self._team_of_cluster: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self._kmeans is not None

    # ------------------------------------------------------------------ crops
    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """``(N, D)`` embeddings of ``N`` BGR crops (see :meth:`fit_embeddings`)."""
        return self.embedder.embed(list(crops))

    def fit(self, crops: Sequence[np.ndarray]) -> Self:
        """Learn the teams from player crops (at least ``n_teams`` of them)."""
        return self.fit_embeddings(self.embed(crops))

    def predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Team index ``0..n_teams-1`` per crop."""
        return self.predict_embeddings(self.embed(crops))

    def fit_predict(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        embeddings = self.embed(crops)
        return self.fit_embeddings(embeddings).predict_embeddings(embeddings)

    # ------------------------------------------------------------- embeddings
    def fit_embeddings(self, embeddings: np.ndarray) -> Self:
        """Like :meth:`fit` on precomputed :meth:`embed` output (lets callers embed once)."""
        from sklearn.cluster import KMeans

        features = np.asarray(embeddings, dtype=np.float32)
        if features.ndim != 2 or len(features) < self.n_teams:
            raise ValueError(
                f"Need at least {self.n_teams} embeddings to fit, got shape {features.shape}"
            )
        if self.max_fit_samples is not None and len(features) > self.max_fit_samples:
            rng = np.random.default_rng(self.seed)
            features = features[
                rng.choice(len(features), self.max_fit_samples, replace=False)
            ]
        embeddings = features
        self._umap = None
        if self.reducer == Reducer.UMAP:
            if len(features) >= MIN_UMAP_SAMPLES:
                features = self._fit_umap(features)
            else:
                logger.info("Only %d crops: clustering without UMAP", len(features))
        spare = (
            len(embeddings) >= MIN_SPARE_SAMPLES
            and len(embeddings) > self.n_teams
            and embeddings.shape[1] >= MIN_SPARE_DIMS
        )
        n_clusters = self.n_teams + 1 if spare else self.n_teams
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=self.seed)
        labels = kmeans.fit_predict(features)
        centres = kmeans.cluster_centers_
        sizes = np.bincount(labels, minlength=n_clusters)
        joined = None
        if spare:
            kept, joined = _one_team(embeddings, labels, centres, sizes)
            sizes[kept] += sizes[joined]
            sizes[joined] = -1  # sorts last
        by_size = np.argsort(-sizes, kind="stable")[: self.n_teams]
        teams = sorted(by_size[:2], key=lambda c: centres[c, 0])
        self._team_of_cluster = np.empty(n_clusters, dtype=int)
        self._team_of_cluster[[*teams, *by_size[2:]]] = np.arange(self.n_teams)
        if joined is not None:
            self._team_of_cluster[joined] = self._team_of_cluster[kept]
        self._kmeans = kmeans
        logger.info(
            "Fitted %d teams on %d crops (sizes %s)",
            self.n_teams,
            len(features),
            np.bincount(self._team_of_cluster[labels], minlength=self.n_teams).tolist(),
        )
        return self

    def predict_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Like :meth:`predict` on precomputed :meth:`embed` output."""
        if self._kmeans is None or self._team_of_cluster is None:
            raise RuntimeError("TeamClassifier is not fitted; call fit() first")
        features = np.asarray(embeddings, dtype=np.float32)
        if len(features) == 0:
            return np.zeros(0, dtype=int)
        if self._umap is not None:
            features = self._umap.transform(features)
        return self._team_of_cluster[self._kmeans.predict(features)]

    def warm_up(self) -> None:
        """Compile UMAP now (about 7 s, once per process) instead of in the first fit.

        For a caller with other work to do meanwhile: ``Pipeline.run`` calls it
        on a thread during the video pass. It changes neither the classifier
        nor its results, and does nothing when the fit will not use UMAP. The
        neighbour search UMAP takes from 4096 crops on still compiles in the fit.
        """
        most = self.max_fit_samples
        if self.reducer == Reducer.UMAP and (most is None or most >= MIN_UMAP_SAMPLES):
            _compile_umap()

    def _fit_umap(self, features: np.ndarray) -> np.ndarray:
        import umap

        self._umap = umap.UMAP(
            n_components=self.umap_components,
            n_neighbors=min(self.umap_neighbors, len(features) - 1),
            min_dist=self.umap_min_dist,
            random_state=self.seed,
            n_jobs=1,  # implied by random_state; set to silence UMAP's warning
        )
        return self._umap.fit_transform(features)

    def __repr__(self) -> str:
        return (
            f"TeamClassifier(embedder={type(self.embedder).__name__}, n_teams={self.n_teams}, "
            f"reducer={self.reducer!r}, fitted={self.is_fitted})"
        )


def _one_team(
    embeddings: np.ndarray, labels: np.ndarray, centres: np.ndarray, sizes: np.ndarray
) -> tuple[int, int]:
    """The two clusters to join, one of ``n_teams + 1`` being too many, larger first.

    Whether two clusters are one kit is asked of the embeddings: UMAP lays
    groups out at distances that say little about how alike they are.
    """
    from sklearn.neighbors import NearestNeighbors

    *largest, smallest = np.argsort(-sizes, kind="stable")
    if sizes[smallest] == 0:  # fewer different crops than clusters: no team to join
        return largest[0], smallest
    # no more neighbours than a crop has in its own cluster
    n_neighbors = max(1, min(LINK_NEIGHBORS, sizes[largest].min() - 1))
    near = NearestNeighbors(n_neighbors=n_neighbors).fit(embeddings).kneighbors()[1]
    near = labels[near]

    def links(pair: tuple[int, int]) -> float:
        a, b = pair
        found = (near[labels == a] == b).sum() + (near[labels == b] == a).sum()
        at_random = 2 * n_neighbors * sizes[a] * sizes[b] / len(labels)
        return float(found / at_random)

    closest = max(combinations(largest, 2), key=links)
    if links(closest) >= ONE_KIT_LINKS:
        return closest
    distances = np.linalg.norm(centres[largest] - centres[smallest], axis=1)
    return largest[distances.argmin()], smallest


@cache
def _compile_umap() -> None:
    """Fit and transform made-up points: numba compiles UMAP's functions at their first call."""
    import umap

    points = np.random.default_rng(0).normal(size=(40, 8)).astype(np.float32)
    fitted = umap.UMAP(n_components=3, random_state=0, n_jobs=1).fit(points)
    # Not all the points: UMAP looks up the embedding of the array it was fitted on.
    fitted.transform(points[:5])
