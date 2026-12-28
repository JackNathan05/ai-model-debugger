"""Intervention laboratory, API side (ADR-004): patch sources, result enrichment, Reproduce and
research-record gating.

The worker measures; the API judges, because only the API has the saved attribution graphs and
the feature dictionary. When an intervene result is first fetched the API adds, and saves once:

- ``applied[i].reference_max`` / ``out_of_range`` from the dictionary (ADR-004 decision 5);
- ``evidence`` (decision 7), including the graph-direction check;
- ``reproduction`` when the job re-ran an earlier one (POST /api/jobs/{id}/reproduce).

Results saved before ADR-004 (no ``runs``) are returned unchanged.

The params of every intervene job are saved next to its result under "<job_id>.intervene-params"
so the job can be reproduced exactly.
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Callable

from fastapi import FastAPI

from aimd.api.errors import ApiError, not_found
from aimd.api.graph_routes import reserve_key
from aimd.contracts import (
    ErrorCode,
    Evidence,
    Experiment,
    ExperimentUpdate,
    InterveneParams,
    JobInfo,
    JobStatus,
    JobType,
    Reproduction,
    ValidationStatus,
)
from aimd.dictionary import DEFAULT_DICTIONARY_DIR
from aimd.dictionary.store import DictionaryStore
from aimd.ports import ExperimentStore, NotFoundError
from aimd.registry import Registry, RegistryError

log = logging.getLogger("aimd.api.interventions")

PARAMS_SUFFIX = ".intervene-params"

DELTA_THRESHOLD = 0.05
KL_THRESHOLD = 0.01
CONTROLS_REQUIRED = 10
THRESHOLDS = {"delta_target_prob": DELTA_THRESHOLD, "kl": KL_THRESHOLD, "controls_required": float(CONTROLS_REQUIRED)}
REPRO_TOLERANCE = 1e-4

LABELS = {
    0: "No measurable effect on this prompt",
    1: "Changes the output on this prompt",
    2: "Specific effect on this prompt: larger than {n} matched controls",
}

SUPPORTED_MESSAGE = (
    "Mark a hypothesis Supported only after an intervention reaches evidence level 2 (a specific effect "
    "larger than 10 matched controls). None of this experiment's interventions has reached it yet."
)
SUPPORTED_HINT = (
    "Run the intervention with 10 matched controls in the Intervention lab. Until then, record the "
    "result as Inconclusive."
)

FetchResult = Callable[[str], dict]
Submit = Callable[[Experiment, InterveneParams], JobInfo]


def params_key(job_id: str) -> str:
    return f"{job_id}{PARAMS_SUFFIX}"


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def max_difference(orig: dict, payload: dict) -> float | None:
    """The largest difference in probability between two runs of the same intervention. None when they have nothing in common."""
    orig_runs = orig.get("runs") or [{
        "mode": "frozen" if orig.get("freeze_attention", True) else "free",
        "baseline_top_k": orig.get("baseline_top_k", []), "modified_top_k": orig.get("modified_top_k", []),
    }]
    by_mode = {r["mode"]: r for r in orig_runs}
    diffs: list[float] = []
    for run in payload["runs"]:
        o = by_mode.get(run["mode"])
        if o is None:
            continue
        for key in ("target_prob_before", "target_prob_after"):
            if o.get(key) is not None and run.get(key) is not None:
                diffs.append(abs(float(run[key]) - float(o[key])))
        for key in ("baseline_top_k", "modified_top_k"):
            old = {t["token_id"]: float(t["prob"]) for t in o.get(key, [])}
            diffs += [abs(float(t["prob"]) - old[t["token_id"]]) for t in run.get(key, []) if t["token_id"] in old]
    if not diffs:
        return None
    worst = max(diffs)
    return 1.0 if math.isnan(worst) else worst


class InterventionSupport:
    def __init__(self, store: ExperimentStore, reg: Registry, dictionary_root: Path | None,
                 fetch_result: FetchResult):
        self.store = store
        self.reg = reg
        self.root = Path(dictionary_root) if dictionary_root is not None else DEFAULT_DICTIONARY_DIR
        self.fetch_result = fetch_result
        self._dicts: dict[str, DictionaryStore | None] = {}

    # -- submit ------------------------------------------------------------------------------
    def prepare(self, experiment: Experiment, params: InterveneParams) -> InterveneParams:
        """Resolve patch sources on other experiments to their canonical token ids."""
        ivs = []
        for iv in params.interventions:
            src = iv.source
            if src is None:
                ivs.append(iv)
                continue
            token_ids = None  # the client never supplies ids; None = this experiment's own prompt
            if iv.op == "patch" and src.experiment_id is not None and src.experiment_id != experiment.id:
                token_ids = self._source_token_ids(experiment, src.experiment_id)
            ivs.append(iv.model_copy(update={"source": src.model_copy(update={"token_ids": token_ids})}))
        return params.model_copy(update={"interventions": ivs})

    def _source_token_ids(self, experiment: Experiment, source_id: str) -> list[int]:
        try:
            other = self.store.get_experiment(source_id)
        except NotFoundError:
            raise ApiError(400, ErrorCode.invalid_request,
                           f"The patch copies from experiment {source_id!r}, which does not exist.",
                           "Pick the source experiment again from the list.") from None
        if (other.load.model_id, other.load.transcoder_set_id) != (experiment.load.model_id,
                                                                   experiment.load.transcoder_set_id):
            raise ApiError(
                400, ErrorCode.invalid_request,
                f"A patch can only copy a feature's activation from an experiment that uses the same model and "
                f"transcoder set. This experiment uses {experiment.load.model_id} with "
                f"{experiment.load.transcoder_set_id}; the source uses {other.load.model_id} with "
                f"{other.load.transcoder_set_id}.",
                "Pick a source experiment with the same model and transcoder set.")
        if not other.input_token_ids:
            raise ApiError(
                400, ErrorCode.invalid_request,
                "The source experiment has not been run yet, so its tokens are not known.",
                "Run any job on the source experiment first (for example Generate), then try the patch again.")
        return list(other.input_token_ids)

    def remember(self, job_id: str, params: InterveneParams) -> None:
        self.store.save_result(params_key(job_id), params.model_dump(mode="json"))

    def params_of(self, job_id: str) -> InterveneParams | None:
        try:
            return InterveneParams.model_validate(self.store.get_result(params_key(job_id)))
        except NotFoundError:
            return None

    # -- enrichment --------------------------------------------------------------------------
    @staticmethod
    def needs_enrichment(payload: dict) -> bool:
        return payload.get("kind") == "intervene" and bool(payload.get("runs")) and payload.get("evidence") is None

    def enrich(self, job: JobInfo, payload: dict) -> dict:
        """Add reference maxima, out_of_range, evidence and reproduction to an intervene result.

        Never makes the result unreachable: on an unexpected error the result is returned
        without evidence (and enrichment is tried again on the next fetch)."""
        if not self.needs_enrichment(payload):
            return payload
        try:
            experiment = self.store.get_experiment(job.experiment_id)
        except NotFoundError:
            return payload
        try:
            return self._enrich(job, experiment, copy.deepcopy(payload))
        except Exception:  # a corrupt dictionary file, an odd saved graph, ...
            log.exception("could not add evidence to intervene result %s", job.job_id)
            return payload

    def _enrich(self, job: JobInfo, experiment: Experiment, payload: dict) -> dict:
        dictionary = self._dictionary(experiment.load.transcoder_set_id)
        any_out = False
        for a in payload.get("applied") or []:
            iv = a["intervention"]
            ref = None
            if dictionary is not None:
                stats = dictionary.stats(iv["layer"], iv["feature"])
                ref = stats["max_activation"] if stats else None
            target = float(iv["value"])
            a["reference_max"] = ref
            a["out_of_range"] = target < 0 or (ref is not None and target > ref)
            any_out = any_out or a["out_of_range"]
        payload["out_of_range"] = any_out
        payload["evidence"] = self._evidence(experiment, payload).model_dump(mode="json")
        params = self.params_of(job.job_id)
        if params is not None and params.reproduces_job_id:
            rep = self._reproduction(payload, params.reproduces_job_id)
            payload["reproduction"] = rep.model_dump(mode="json") if rep else None
        return payload

    def _dictionary(self, set_id: str) -> DictionaryStore | None:
        if set_id not in self._dicts:
            try:
                tc = self.reg.transcoder_set(set_id)
            except RegistryError:
                self._dicts[set_id] = None
            else:
                self._dicts[set_id] = DictionaryStore.for_set(tc.id, tc.revision, self.root)
        return self._dicts[set_id]

    @staticmethod
    def _measured_run(payload: dict) -> dict:
        runs = payload["runs"]
        return next((r for r in runs if r["mode"] == "free"), None) or next(
            (r for r in runs if r["mode"] == "frozen"), runs[0])

    def _evidence(self, experiment: Experiment, payload: dict) -> Evidence:
        run = self._measured_run(payload)
        mode_words = "with attention free" if run["mode"] == "free" else "with attention fixed (no free run)"
        delta, kl = float(run["delta_target_prob"]), float(run["kl_divergence"])
        target = payload.get("target_token") or {}
        token = target.get("token", "the target token")
        circuit = payload.get("circuit_job_id")
        kind = "random sets of similar features" if circuit else "matched controls"
        controls = payload.get("controls")
        n_controls = len(controls or [])
        beaten = None if controls is None else sum(1 for c in controls if abs(delta) > abs(c["delta_target_prob"]))

        reasons = [f"Measured {mode_words}: p({token!r}) changed by {delta:+.3f} (threshold ±{DELTA_THRESHOLD}) "
                   f"and the KL divergence is {kl:.3f} (threshold {KL_THRESHOLD})."]
        direction, direction_reason = self._graph_direction(experiment, payload, target.get("token_id"), delta)
        if abs(delta) < DELTA_THRESHOLD and kl < KL_THRESHOLD:
            reasons.append("Both are below their thresholds, so there is no measurable effect on this prompt.")
            return Evidence(level=0, label=LABELS[0], reasons=reasons, graph_direction=direction,
                            controls_beaten=beaten, controls_run=n_controls, thresholds=dict(THRESHOLDS))

        missing = []
        if abs(delta) < DELTA_THRESHOLD:  # ADR-010 decision 3: a change in the rest of the output is not enough
            missing.append(f"the answer itself moved by less than {DELTA_THRESHOLD * 100:.0f} points")
        reasons.append(direction_reason)
        if direction == "disagrees":
            missing.append("the change is opposite to the graph's prediction")
        if n_controls < CONTROLS_REQUIRED:
            reasons.append(f"{n_controls} {kind} ran; level 2 needs {CONTROLS_REQUIRED}."
                           + (f" {payload['controls_note']}" if payload.get("controls_note") else ""))
            missing.append(f"fewer than {CONTROLS_REQUIRED} {kind} ran")
        elif beaten == n_controls:
            reasons.append(f"The change is larger than all {n_controls} {kind}.")
        else:
            reasons.append(f"The change is larger than {beaten} of {n_controls} {kind}; "
                           "level 2 needs all of them.")
            missing.append("some controls changed the output as much")
        if payload.get("out_of_range"):
            reasons.append("At least one target value is outside the range this feature reaches on real text, "
                           "so the evidence is capped at level 1.")
            missing.append("a target value is out of range")
        if missing:
            reasons.append("Not level 2: " + "; ".join(missing) + ".")
            return Evidence(level=1, label=LABELS[1], reasons=reasons, graph_direction=direction,
                            controls_beaten=beaten, controls_run=n_controls, thresholds=dict(THRESHOLDS))
        label = "Specific effect of the whole circuit on this prompt: larger than {n} random sets of similar features" \
            if circuit else LABELS[2]
        reasons.append("Level 3 (robust across a prompt set) is not assessed by a single run.")
        return Evidence(level=2, label=label.format(n=n_controls), reasons=reasons, graph_direction=direction,
                        controls_beaten=beaten, controls_run=n_controls, thresholds=dict(THRESHOLDS))

    # Graph direction --------------------------------------------------------------------------
    def _graph_direction(self, experiment: Experiment, payload: dict, token_id: int | None,
                         delta: float) -> tuple[str, str]:
        """Compare the measured change with the newest saved graph that explains the token.

        Prediction: the sum over interventions of edge_weight x (target - original) / original,
        where edge_weight is the graph's edge from the feature node to the token's logit node.
        Edge weights are activation-scaled attributions, so this is their linear estimate of the
        logit change (a feature with original activation 0 is never a graph node and adds nothing).
        """
        if payload.get("circuit_job_id"):
            return self._circuit_direction(payload["circuit_job_id"], token_id, delta)
        if token_id is None:
            return "no_graph", "No target token was recorded, so the graph direction was not checked."
        graph = None
        for job in reversed(self.store.list_jobs(experiment.id)):
            if job.job_type is not JobType.attribute or job.status in (JobStatus.failed, JobStatus.cancelled):
                continue
            result = self._load(job.job_id)
            if result and any(t.get("token_id") == token_id for t in result.get("logit_targets", [])):
                graph = (job.job_id, result)
                break
        if graph is None:
            return "no_graph", ("No saved attribution graph explains this token, so the graph direction "
                                "was not checked.")
        job_id, result = graph
        logit = f"l:{token_id}"
        weights = {e["source"]: float(e["weight"]) for e in result.get("edges", []) if e["target"] == logit}
        reserve = None
        predicted, found = 0.0, 0
        for a in payload.get("applied") or []:
            iv = a["intervention"]
            node = f"f:L{iv['layer']}:P{iv['position']}:{iv['feature']}"
            w = weights.get(node)
            if w is None:
                if reserve is None:
                    reserve = self._reserve_weights(job_id, logit)
                w = reserve.get(node)
            orig = float(a["original_activation"])
            if w is None or orig <= 0:
                continue
            found += 1
            predicted += w * (float(iv["value"]) - orig) / orig
        if not found:
            return "not_in_graph", ("The newest attribution graph for this token has no edge from the intervened "
                                    "feature(s) to it, so the direction could not be checked.")
        if abs(predicted) < 1e-9 or abs(delta) < 1e-6:
            # Nothing to compare: the values were not actually changed, or the output did not move.
            return "not_in_graph", ("There is no direction to compare: the intervention did not change the "
                                    "feature's value, or the output did not move.")
        if _sign(predicted) * _sign(delta) > 0:
            return "agrees", ("The change is in the direction the attribution graph predicts "
                              f"(graph job {job_id}).")
        return "disagrees", ("The change is not in the direction the attribution graph predicts "
                             f"(graph job {job_id}).")

    def _circuit_direction(self, circuit_job_id: str, token_id: int | None, delta: float) -> tuple[str, str]:
        """The same prediction for a circuit switched off, from the full graph's edges saved with the circuit."""
        circuit = self._load(circuit_job_id)
        if circuit is None or circuit["target"]["token_id"] != token_id:
            return "no_graph", "The circuit is for another output token, so the graph direction was not checked."
        direct = [float(f["direct"]) for f in circuit["features"]]
        if not any(direct) or abs(sum(direct)) < 1e-9 or abs(delta) < 1e-6:
            return "not_in_graph", ("There is no direction to compare: the circuit has no direct effect on the "
                                    "output in the graph, or the output did not move.")
        same = _sign(-sum(direct)) * _sign(delta) > 0
        return ("agrees" if same else "disagrees",
                f"The change is {'' if same else 'not '}in the direction the attribution graph predicts from the "
                "circuit's direct connections to the output.")

    def _reserve_weights(self, job_id: str, logit: str) -> dict[str, float]:
        try:
            reserve = self.store.get_result(reserve_key(job_id))
        except NotFoundError:
            return {}
        nodes = reserve.get("nodes", [])
        try:
            t_idx = next(i for i, n in enumerate(nodes) if n.get("id") == logit)
        except StopIteration:
            return {}
        return {nodes[s]["id"]: float(w) for s, t, w in reserve.get("edges", []) if t == t_idx}

    def _load(self, job_id: str) -> dict | None:
        try:
            return self.fetch_result(job_id)
        except ApiError:
            return None

    # Reproduction ----------------------------------------------------------------------------
    def _reproduction(self, payload: dict, of_job_id: str) -> Reproduction | None:
        orig = self._load(of_job_id)
        if orig is None or orig.get("kind") != "intervene":
            return None
        worst = max_difference(orig, payload)
        if worst is None:  # nothing comparable (no mode in common): report a mismatch
            return Reproduction(of_job_id=of_job_id, max_abs_diff=1.0, matches=False, tolerance=REPRO_TOLERANCE)
        return Reproduction(of_job_id=of_job_id, max_abs_diff=worst, matches=worst <= REPRO_TOLERANCE, tolerance=REPRO_TOLERANCE)

    # Research record --------------------------------------------------------------------------
    def check_record_update(self, experiment: Experiment, update: ExperimentUpdate) -> None:
        """'Supported' needs an intervention at evidence level 2 (ADR-004 decision 7)."""
        if "validation_status" not in update.model_fields_set:
            return
        if update.validation_status is not ValidationStatus.supported:
            return
        if experiment.validation_status is ValidationStatus.supported:
            return  # already recorded; not changed retroactively
        for job in self.store.list_jobs(experiment.id):
            if job.job_type is not JobType.intervene or job.status in (JobStatus.failed, JobStatus.cancelled):
                continue
            result = self._load(job.job_id)
            evidence = (result or {}).get("evidence") or {}
            if int(evidence.get("level", 0)) >= 2:
                return
        raise ApiError(409, ErrorCode.invalid_request, SUPPORTED_MESSAGE, SUPPORTED_HINT)


def install_intervention_routes(app: FastAPI, store: ExperimentStore, support: InterventionSupport,
                                submit: Submit) -> None:
    @app.post("/api/jobs/{job_id}/reproduce", response_model=JobInfo, status_code=202)
    def reproduce(job_id: str) -> JobInfo:
        """Re-run an intervention with the same params, experiment, load and token ids."""
        try:
            job = store.get_job(job_id)
        except NotFoundError:
            raise not_found("job", job_id) from None
        if job.job_type is not JobType.intervene:
            raise ApiError(400, ErrorCode.invalid_request,
                           f"This is a {job.job_type.value} job; only interventions can be reproduced.")
        try:
            experiment = store.get_experiment(job.experiment_id)
        except NotFoundError:
            raise not_found("experiment", job.experiment_id) from None
        params = support.params_of(job_id)
        if params is None:  # jobs from before params were saved: rebuild them from the result's echo
            result = support._load(job_id)
            if not result or result.get("kind") != "intervene" or not result.get("interventions"):
                raise ApiError(400, ErrorCode.invalid_request,
                               "This intervention's settings were not saved, so it cannot be re-run exactly.",
                               "Run the intervention again from the Intervention lab.")
            params = InterveneParams(prompt=experiment.prompt, interventions=result["interventions"],
                                     freeze_attention=result.get("freeze_attention", True),
                                     generation=result.get("generation"))
        params = params.model_copy(update={"prompt": experiment.prompt, "reproduces_job_id": job_id})
        return submit(experiment, params)
