"""Write each improvement operation directly to one CSV, in execution order."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import traceback
from typing import Any, Callable, Iterator


SCORE_DIMENSIONS = (
    "motivational_depth", "conflict_and_stakes", "emotional_credibility",
    "relational_subtext", "thematic_resonance",
)
# proposed_* counts mean requested, applied to the trial graph, or transferred,
# according to row_type; they count creations, not net changes or property edits.
CSV_COLUMNS = (
    "run_id", "graph_id", "row_type", "round_number", "target_node_id",
    "target_node_types", "attempt_in_round", "step_number", "step_id",
    "started_at_utc", "ended_at_utc", "run_status", "stop_reason",
    "node_iteration_status", "step_error_message", "proposer_status",
    "proposer_model", "candidate_operation_count",
    "proposed_node_count", "proposed_relationship_count", "temp_graph_create_status",
    "proposal_apply_status", "graph_operation_count", "query_sequence",
    "query_id", "query_title", "query_type", "query_status",
    "violation_Query_count", "violation_summary", "judge_status", "judge_model",
    "judge_attempt_count", "prompt_word_count", "prompt_char_count",
    *(f"{dimension}_{suffix}" for dimension in SCORE_DIMENSIONS
      for suffix in ("before_score", "after_score", "delta")),
    "judge_verdict", "transfer_status",
    "source_node_count", "temporary_node_count", "node_count_delta",
    "source_relationship_count", "temporary_relationship_count", "relationship_count_delta",
    "error_message",
)
LogEvent = Callable[..., None]
LogException = Callable[..., None]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _add_exception_note(exc: BaseException, note: str) -> None:
    if hasattr(exc, "add_note"):
        exc.add_note(note)
    else:
        # Preserve diagnostic notes on Python 3.10 without masking the error.
        exc.__notes__ = [*getattr(exc, "__notes__", []), note]


class LoopExceptionLog:
    """Append full exceptions immediately; create no file for an error-free run."""

    def __init__(self, directory: Path, run_id: str, graph_id: str) -> None:
        directory = Path(directory)
        if directory.resolve().is_relative_to((Path(__file__).parent / "test_outputs").resolve()):
            raise ValueError("test_outputs is a read-only archive; choose another output directory")
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        self.path = directory / f"exception_log_{timestamp}.txt"
        self.run_id, self.graph_id = run_id, graph_id
        self.context: dict[str, Any] = {}
        self.last_exception: BaseException | None = None

    def write(self, exc: BaseException, *, stage: str, **fields: Any) -> None:
        self.last_exception = exc
        context = {**self.context, **fields}
        details = " ".join(f"{key}={value}" for key, value in context.items())
        entry = (
            f"[{utc_now()}] stage={stage} run_id={self.run_id} graph_id={self.graph_id} {details}\n"
            + "".join(traceback.format_exception(exc)) + "\n"
        )
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as output:
                output.write(entry)
        except OSError as logging_error:
            _add_exception_note(exc, f"Exception log output failed: {type(logging_error).__name__}: {logging_error}")


class ImprovementCSVLog:
    def __init__(self, path: Path, run_id: str, graph_id: str) -> None:
        path = Path(path)
        if path.resolve().is_relative_to((Path(__file__).parent / "test_outputs").resolve()):
            raise ValueError("test_outputs is a read-only archive; choose another output directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.output = path.open("w", encoding="utf-8-sig", newline="")
        self.run_id, self.graph_id = run_id, graph_id
        self.writer = csv.DictWriter(
            self.output, fieldnames=CSV_COLUMNS, quoting=csv.QUOTE_ALL,
            delimiter=",", quotechar='"', doublequote=True, lineterminator="\n",
        )
        self.writer.writeheader()
        self.output.flush()

    def write(self, row_type: str, **fields: Any) -> None:
        processing_error = sys.exc_info()[1]
        try:
            self.writer.writerow({
                "run_id": self.run_id, "graph_id": self.graph_id,
                "row_type": row_type, **fields,
            })
            self.output.flush()
        except Exception as exc:
            if processing_error is None:
                raise
            _add_exception_note(processing_error, f"CSV output failed: {type(exc).__name__}: {exc}")

    def close(self) -> None:
        self.output.close()


@contextmanager
def logged_operation(
    log_event: LogEvent | None, row_type: str, status_key: str, **fields: Any,
) -> Iterator[dict[str, Any]]:
    """Write only this operation's fields as soon as it finishes or fails."""
    fields["started_at_utc"] = utc_now()
    try:
        yield fields
    except BaseException as exc:
        fields[status_key] = "error"
        fields["error_message"] = f"{type(exc).__name__}: {exc}"
        raise
    else:
        fields.setdefault(status_key, "success")
    finally:
        if row_type in ("proposal", "judge"):
            fields.setdefault("ended_at_utc", utc_now())
        if log_event is not None:
            log_event(row_type, **fields)
