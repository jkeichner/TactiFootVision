"""Writing an annotated video from a pipeline result."""

import inspect
import logging
import os
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from math import gcd
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from tactifoot_vision.analysis.velocity import velocities
from tactifoot_vision.data.video import VideoReader
from tactifoot_vision.enums import OverlayPosition
from tactifoot_vision.pipeline.result import PipelineResult
from tactifoot_vision.viz.annotate import FrameAnnotator
from tactifoot_vision.viz.radar import PitchRadar, check_overlay, overlay

logger = logging.getLogger(__name__)

# render_video's default number of drawing threads stops here: with an overlay one
# or two already outrun the single-threaded encoder, a bird's-eye view gains up to 4.
MAX_WORKERS = 4


def render_video(
    result: PipelineResult,
    source: str | Path | None,
    output: str | Path,
    annotator: FrameAnnotator | None = None,
    radar: PitchRadar | Literal[False] | None = None,
    overlay_position: OverlayPosition | str = OverlayPosition.BOTTOM_CENTER,
    overlay_width_fraction: float = 0.25,
    overlay_alpha: float = 0.8,
    overlay_padding: int = 10,
    fps: float | None = None,
    progress: bool = True,
    birds_eye: bool = False,
    ball_carriers: Sequence[int | None] | None = None,
    workers: int | None = None,
) -> Path:
    """Re-read ``source`` and write the frames in ``result`` annotated to an mp4.

    Only processed frames are written (matched by :attr:`FrameResult.index`),
    so a result computed with ``stride=k`` plays at ``source fps / k`` and
    keeps real-time speed (for evenly spaced frames; a warning says otherwise).

    Args:
        result: pipeline output for ``source``.
        source: the video the result was computed on; ``None`` uses
            ``result.video_path``. Its frame size must match the result and it
            must hold every frame of the result (``RuntimeError`` otherwise).
        output: ``.mp4`` path to write (parent folders are created).
        annotator: frame drawing; default ``FrameAnnotator(pitch=result.pitch)``.
            Each frame is drawn, by the annotator and the radar, with
            ``history=result.window(index, seconds)`` for the longest
            ``trail_seconds`` among the drawers (ADR 0003).
        radar: pitch overlay; default ``PitchRadar(pitch=result.pitch)``,
            ``False`` for none. With ``velocity_seconds`` it is drawn with
            each frame's :func:`tv.analysis.velocities(result)
            <tactifoot_vision.analysis.velocities>` (default window and
            ``max_speed``), computed once before ``output`` is opened.
        overlay_position, overlay_width_fraction, overlay_alpha, overlay_padding:
            see :func:`overlay`.
        fps: output frame rate; default derived from the source and the stride.
        progress: show a progress bar.
        birds_eye: write the bird's-eye video instead: each frame is the radar
            drawn on the frame warped onto the pitch (``radar.draw(frame_result,
            frame=frame, history=history, velocities=...)``), at the radar's
            size rounded up to even numbers of pixels (the encoder needs
            them). The annotator and the overlay settings are not used;
            ``radar=False`` is an error.
        ball_carriers: one ``tracker_id`` or ``None`` per frame of
            ``result.frames``, as :func:`tv.analysis.ball_carriers
            <tactifoot_vision.analysis.ball_carriers>` returns; each frame's
            goes to ``annotator.annotate(..., ball_carrier=...)``, which rings
            that person. Not drawn with ``birds_eye``, but its length is
            still checked.
        workers: how many frames are drawn at once, each on its own thread;
            default half the CPUs, at most ``MAX_WORKERS``. The video is the
            same for any number. The annotator and the radar are shared by the
            threads and called in no fixed order, which their statelessness
            allows (ADR 0003); a subclass that keeps state needs ``workers=1``.

    Returns:
        The written path. Settings are checked before ``output`` is opened, an
        ``output`` that is the source file (same path, symlink or hard link)
        is refused, and a failed render deletes the partial ``output``.
    """
    if not result.frames:
        raise ValueError("The result has no frames to render")
    if source is None:
        if result.video_path is None:
            raise ValueError("The result has no video_path; pass the source video")
        source = result.video_path
    output = Path(output)
    if _same_file(output, Path(source)):
        raise ValueError(f"output {output} is the source video; pick another path")
    check_render_options(
        overlay_position=overlay_position,
        overlay_width_fraction=overlay_width_fraction,
        overlay_alpha=overlay_alpha,
        overlay_padding=overlay_padding,
        fps=fps,
        radar=radar,
        birds_eye=birds_eye,
        workers=workers,
    )
    if workers is None:
        workers = min(MAX_WORKERS, max(1, (os.process_cpu_count() or 1) // 2))
    if ball_carriers is not None and len(ball_carriers) != len(result.frames):
        raise ValueError(
            f"ball_carriers has {len(ball_carriers)} entries but the result has "
            f"{len(result.frames)} frames; pass one per frame of result.frames"
        )
    reader = VideoReader(source)
    if reader.size != tuple(result.frame_size):
        raise ValueError(
            f"{reader.path} is {reader.size[0]}x{reader.size[1]} but the result was "
            f"computed on {result.frame_size[0]}x{result.frame_size[1]} frames"
        )
    if abs(reader.fps - result.fps) > 1e-3:
        logger.warning(
            "%s runs at %.2f fps, the result at %.2f fps: is it the same video?",
            reader.path,
            reader.fps,
            result.fps,
        )
    by_index = {f.index: f for f in result.frames}
    carriers = (
        dict.fromkeys(by_index)
        if ball_carriers is None
        else {f.index: c for f, c in zip(result.frames, ball_carriers, strict=True)}
    )
    indices = sorted(by_index)
    step = _stride(indices)
    if len(set(np.diff(indices))) > 1:
        logger.warning(
            "Frames are unevenly spaced; the video will not play in real time"
        )
    if fps is None:
        fps = reader.fps / step
    if birds_eye:
        annotator = None  # not drawn, so not built or checked
    else:
        annotator = annotator or FrameAnnotator(pitch=result.pitch)
    if radar is None:
        radar = PitchRadar(pitch=result.pitch)
    for part in (annotator, radar):
        if part and part.pitch != result.pitch:
            raise ValueError(
                f"{type(part).__name__} draws {part.pitch} but the result uses "
                f"{result.pitch}; pass pitch=result.pitch"
            )
    trail_seconds = _longest_trail(annotator, radar)
    velocities_by_index = (
        {f.index: v for f, v in zip(result.frames, velocities(result), strict=True)}
        if radar and radar.velocity_seconds
        else dict.fromkeys(by_index)
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    size = _even_size(radar.size) if birds_eye and radar else reader.size
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV cannot write {output}")

    def draw(index: int, frame: np.ndarray) -> np.ndarray:
        frame_result = by_index[index]
        history = result.window(index, trail_seconds) if trail_seconds else None
        if birds_eye:  # check_render_options: there is a radar
            image = radar.draw(
                frame_result, frame=frame, history=history,
                velocities=velocities_by_index[index],
            )  # fmt: skip
            return cv2.copyMakeBorder(
                image, 0, size[1] - image.shape[0], 0, size[0] - image.shape[1],
                cv2.BORDER_REPLICATE,
            )  # fmt: skip
        image = annotator.annotate(
            frame, frame_result, history=history, ball_carrier=carriers[index]
        )
        if not radar:
            return image
        return overlay(
            image,
            radar.draw(
                frame_result,
                history=history,
                frame_size=result.frame_size,
                velocities=velocities_by_index[index],
            ),
            position=overlay_position,
            width_fraction=overlay_width_fraction,
            alpha=overlay_alpha,
            padding=overlay_padding,
        )

    bar = None
    if progress:
        from tqdm.auto import tqdm

        bar = tqdm(total=len(indices), desc="Rendering", unit="frame")
    written: set[int] = set()
    complete = False
    # This thread decodes, `drawing` draws and `encoding` writes in frame order.
    drawing = ThreadPoolExecutor(workers, "render-draw")
    encoding = ThreadPoolExecutor(1, "render-encode")
    in_flight: deque[tuple[int, Future[None]]] = deque()

    def finish_oldest() -> None:
        index, encoded = in_flight.popleft()
        encoded.result()  # raises what drawing or writing the frame raised
        written.add(index)
        if bar is not None:
            bar.update()

    try:
        for index, frame in reader.frames(
            start=indices[0], end=indices[-1] + 1, stride=step
        ):
            if index == indices[0] and frame.shape[:2] != reader.size[::-1]:
                raise ValueError(
                    f"{reader.path} decodes to {frame.shape[1]}x{frame.shape[0]} frames "
                    f"but its header says {reader.size[0]}x{reader.size[1]} (rotation "
                    "metadata?); re-encode the video without rotation and rerun the pipeline"
                )
            if index not in by_index:
                continue
            drawn = drawing.submit(draw, index, frame)
            encoded = encoding.submit(lambda drawn=drawn: writer.write(drawn.result()))
            in_flight.append((index, encoded))
            if len(in_flight) >= 2 * workers + 2:  # bounds the memory
                finish_oldest()
        while in_flight:
            finish_oldest()
        if not written:
            raise RuntimeError(
                f"{reader.path} has no frame of the result (first index {indices[0]})"
            )
        if len(written) < len(indices):
            missing = next(i for i in indices if i not in written)
            raise RuntimeError(
                f"{reader.path} ended early: frame {missing} is missing "
                f"({len(written)} of {len(indices)} result frames were rendered)"
            )
        complete = True
    finally:
        # Waits for the frame being written: the writer must be idle to release.
        encoding.shutdown(cancel_futures=True)
        drawing.shutdown(cancel_futures=True)
        writer.release()
        if bar is not None:
            bar.close()
        if not complete:
            output.unlink(missing_ok=True)  # never leave a partial video behind
    logger.info("Wrote %d frames at %.2f fps to %s", len(written), fps, output)
    return output


def check_render_options(**options: Any) -> None:
    """Raise ``ValueError`` for a :func:`render_video` setting it would reject.

    Takes any :func:`render_video` keyword arguments (a name it does not take
    is a ``ValueError``) and checks the values it knows: the overlay settings,
    ``fps``, ``workers``, and ``birds_eye`` with ``radar=False``. The others pass
    unchecked, so a new ``render_video`` parameter needs no change here. A
    run file uses this to fail before the first frame instead of after the
    whole run.
    """
    valid = inspect.signature(render_video).parameters
    unknown = [name for name in options if name not in valid]
    if unknown:
        raise ValueError(
            f"render_video has no argument {unknown[0]!r}; valid: {', '.join(valid)}"
        )
    check_overlay(
        options.get("overlay_position"),
        options.get("overlay_width_fraction"),
        options.get("overlay_alpha"),
        options.get("overlay_padding"),
    )
    fps = options.get("fps")
    if fps is not None and fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    workers = options.get("workers")
    if workers is not None and not (isinstance(workers, int) and workers >= 1):
        raise ValueError(f"workers must be a whole number >= 1, got {workers!r}")
    if options.get("birds_eye") and options.get("radar") is False:
        raise ValueError(
            "birds_eye=True draws the radar on the warped frame; "
            "give it a radar or leave radar unset"
        )


def _longest_trail(*drawers: object) -> float:
    """The longest ``trail_seconds`` among the drawers that have one (0: none)."""
    lengths = [getattr(d, "trail_seconds", None) for d in drawers if d]
    return max((s for s in lengths if s), default=0.0)


def _same_file(output: Path, source: Path) -> bool:
    """Whether writing ``output`` would overwrite ``source``.

    Compares file identity, so a symlink or a hard link to the source counts,
    not only the same path.
    """
    return output.exists() and source.exists() and output.samefile(source)


def _even_size(size: tuple[int, int]) -> tuple[int, int]:
    """``size`` rounded up to even numbers: the encoder drops an odd last row or column."""
    return size[0] + size[0] % 2, size[1] + size[1] % 2


def _stride(indices: list[int]) -> int:
    """Common step between processed frame indices (1 for a single frame)."""
    steps = np.diff(indices)
    return max(1, gcd(*(int(s) for s in steps))) if len(steps) else 1
