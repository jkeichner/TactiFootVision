"""Unsupervised team classification: embed crops, reduce, cluster with k-means."""

import logging
from collections.abc import Sequence
from functools import cache
from typing import Any, Self

import numpy as np

from tactifoot_vision.enums import EmbedderType, Reducer
from tactifoot_vision.teams.embedders import EMBEDDERS, Embedder

logger = logging.getLogger(__name__)

# Below this many crops UMAP fails or returns unstable layouts, and a spare cluster
# would hold a crop or two of a team: cluster directly, into the teams alone.
MIN_UMAP_SAMPLES = 30


class TeamClassifier:
    """Splits player crops into ``n_teams`` teams without labels.

    Crops are embedded (``"siglip"``, ``"resnet"`` or any :class:`Embedder`),
    optionally reduced with UMAP, and clustered with k-means. From
    ``MIN_UMAP_SAMPLES`` crops on there is one cluster more than teams: it takes
    people of neither team (staff, or referees and goalkeepers a detector calls
    players), who otherwise can claim a team's cluster and leave both teams in
    the other. The smallest cluster is the spare one, and its crops
    get the team of the nearest cluster. Team numbers are
    deterministic for the same data and ``seed``: the two largest clusters are
    teams 0 and 1 (ordered by the first coordinate of their centres), further
    teams follow by size.

    >>> classifier = TeamClassifier("siglip").fit(player_crops)
    >>> teams = classifier.predict(crops)

    Args:
        embedder: registry name or an :class:`Embedder` instance.
        n_teams: number of teams.
        reducer: ``"umap"`` or ``None`` (cluster the raw embeddings). ``None``
            can save several seconds on a process's first fit, but it mixed the
            teams up where UMAP did not: on 4 of 106 SoccerNet clips with
            annotated boxes, on 1 with detected ones (``docs/ARCHITECTURE.md``).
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
        self._umap = None
        enough = len(features) >= MIN_UMAP_SAMPLES
        if self.reducer == Reducer.UMAP:
            if enough:
                features = self._fit_umap(features)
            else:
                logger.info("Only %d crops: clustering without UMAP", len(features))
        n_clusters = self.n_teams + enough
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=self.seed)
        labels = kmeans.fit_predict(features)
        centres = kmeans.cluster_centers_
        by_size = np.argsort(-np.bincount(labels, minlength=n_clusters), kind="stable")
        teams = sorted(by_size[:2], key=lambda c: centres[c, 0])
        order = [*teams, *by_size[2 : self.n_teams]]
        self._team_of_cluster = np.empty(n_clusters, dtype=int)
        self._team_of_cluster[order] = np.arange(self.n_teams)
        for spare in by_size[self.n_teams :]:
            distances = np.linalg.norm(centres[order] - centres[spare], axis=1)
            self._team_of_cluster[spare] = distances.argmin()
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


@cache
def _compile_umap() -> None:
    """Fit and transform made-up points: numba compiles UMAP's functions at their first call."""
    import umap

    points = np.random.default_rng(0).normal(size=(40, 8)).astype(np.float32)
    fitted = umap.UMAP(n_components=3, random_state=0, n_jobs=1).fit(points)
    # Not all the points: UMAP looks up the embedding of the array it was fitted on.
    fitted.transform(points[:5])
