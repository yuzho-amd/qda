"""The quantization backend interface the harness builds through, independent of the library behind it.

QDA's harness needs exactly two things from a quantization library: ``plan`` (resolve a recipe and refuse what
would not build or serve, on the CPU, in seconds) and ``build`` (write an offline checkpoint that the serving
engine loads, plus ``resolved.yaml`` and ``build.json``). Everything else -- scoring, scheduling, hand-in checks --
reads the checkpoint, not the library. So the interface is small:

* :class:`Backend` -- ``plan(recipe) -> PlanResult`` and ``build(recipe) -> BuildResult``. AMD Quark
  (``qda_quark.quark_backend``) is the first implementation; another library (llm-compressor, ModelOpt) is one more
  class with the same two methods and its own :class:`MethodSpec` table.
* :class:`MethodSpec` -- what the harness and the agent need to know about one method: its role in a recipe
  (transform, smoothing, solver, observer, tuning), whether it needs gradients, which schemes and module kinds it
  takes, and how it composes. The composition rules live in one place (:func:`check_order`) and read only this.
* :class:`GradientMethod` -- the hook a backpropagation method (AutoRound-style tuning, block-wise reconstruction,
  scale distillation against the original model) would implement. None is implemented in this version: such a
  method is registered with ``needs_grad=True`` and ``plan`` refuses it with a clear message.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol


class Refused(ValueError):
    """The recipe cannot be built as written; the message says why and what to change."""


class Role(StrEnum):
    """Where a method sits in a recipe; the order of roles is the order methods may run in."""

    TRANSFORM = "transform"  # changes the basis of the float model (rotation); first
    SMOOTHING = "smoothing"  # moves scale between a norm/linear and the next linears (awq, autosmoothquant)
    OBSERVER = "observer"  # chooses the grid (imatrix-weighted fit); no weight update
    SOLVER = "solver"  # writes the integer codes with error feedback (gptq, gptaq, qronos)
    TUNING = "tuning"  # gradient-based (autoround, block-wise tuning); not implemented in this version


#: The rank of each role in a recipe's order (lower runs first).
ROLE_RANK = {Role.TRANSFORM: 0, Role.SMOOTHING: 0, Role.OBSERVER: 2, Role.SOLVER: 3, Role.TUNING: 4}


@dataclass(frozen=True)
class MethodSpec:
    """One method of a backend, as the plan checks it and the agent's wiki describes it.

    Attributes:
        name: The recipe key (``gptq``).
        role: Its place in a recipe (:class:`Role`).
        needs_grad: It backpropagates (refused until a :class:`GradientMethod` implements it).
        quantizes: It writes the final codes itself (AWQ in Quark does: it stores the fake-quantized weights, so
            a solver after it would quantize an already-quantized weight).
        schemes: Weight schemes it is valid for (empty: every scheme of the backend).
        moe: It runs on routed experts.
        alone: It must be the only method of the recipe (plus its own companions, ``companions``).
        companions: Methods that must accompany it, in this order (``imatrix`` -> ``imatrix_apply``).
        status: ``ok``, or why it is not offered (``unsupported``: the library cannot do it for this format;
            ``not_implemented``: the interface is reserved).
        doc: One line for the agent.
        settings: Settings the agent may change, with the backend's default and a sensible range.
    """

    name: str
    role: Role
    needs_grad: bool = False
    quantizes: bool = False
    schemes: tuple[str, ...] = ()
    moe: bool = True
    alone: bool = False
    companions: tuple[str, ...] = ()
    status: str = "ok"
    doc: str = ""
    settings: dict[str, str] = field(default_factory=dict)


@dataclass
class PlanResult:
    """What ``plan`` resolved: every quantized module's scheme, the methods in order, the bpw, notes."""

    model_type: str
    schemes: dict[str, str]  # module -> scheme ("bf16" when kept)
    methods: list[str]
    bpw: float
    summary: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


@dataclass
class BuildResult:
    """What ``build`` wrote: the checkpoint directory and its ``build.json`` record."""

    out: Path
    record: dict[str, Any]


class Backend(abc.ABC):
    """A quantization library behind ``qda build`` / ``qda plan``."""

    #: The backend's name, recorded in ``build.json``.
    name: str
    #: Its methods by recipe key.
    methods: dict[str, MethodSpec]

    @abc.abstractmethod
    def plan(self, raw: dict[str, Any], *, base: Path | None = None) -> PlanResult:
        """Resolve and check a recipe on the CPU; raise :class:`Refused` with every reason at once."""

    @abc.abstractmethod
    def build(self, raw: dict[str, Any], *, base: Path | None = None, overwrite: bool = False) -> BuildResult:
        """Build the recipe into its ``out`` directory (a checkpoint the serving engine loads)."""


class GradientMethod(Protocol):
    """Reserved: a method that backpropagates through the (fake-)quantized model.

    A future implementation receives the model after the backend's no-gradient methods ran and before export, the
    calibration batches, and the original model's outputs (or a handle to compute them), and updates rounding
    offsets, clipping ranges, scales or norms in place. It must keep the exported format unchanged (codes on the
    same grid, the same scale layout), so the export and the judge need no change.
    """

    name: str

    def tune(
        self, model: Any, batches: Sequence[Any], teacher: Any, settings: dict[str, Any]
    ) -> dict[str, Any]:
        """Tune ``model`` in place; return a record for ``build.json``."""
        ...


def check_order(names: Sequence[str], methods: dict[str, MethodSpec]) -> list[str]:
    """Every reason the ordered method list ``names`` does not compose (empty when it does).

    The rules, from the roles alone: unknown or unavailable methods are refused; a gradient method is refused
    until implemented; roles run in :data:`ROLE_RANK` order (a transform first, smoothing before the solver);
    one transform and one solver at most; nothing that changes weights after a method that already quantized
    them; an ``alone`` method with nothing but its companions.
    """
    errors: list[str] = []
    specs: list[MethodSpec] = []
    for n in names:
        spec = methods.get(n)
        if spec is None:
            errors.append(
                f"unknown method {n!r}; known: {', '.join(sorted(k for k, v in methods.items() if v.status == 'ok'))}"
            )
            continue
        if spec.needs_grad or spec.status in ("not_implemented", "excluded"):
            errors.append(f"{n}: needs backpropagation/tuning, which is excluded from this search")
            continue
        if spec.status == "companion":
            if not any(n in methods[m].companions for m in names if m in methods):
                errors.append(f"{n}: only as the companion of its method ({spec.doc})")
            continue
        if spec.status != "ok":
            errors.append(f"{n}: {spec.status}: {spec.doc}")
            continue
        specs.append(spec)
    if errors:
        return errors
    for spec in specs:
        if spec.alone:
            allowed = [spec.name, *spec.companions]
            if list(names) != allowed:
                errors.append(
                    f"{spec.name} runs as `{', '.join(allowed)}` and nothing else, got {list(names)}"
                )
            return errors
    ranks = [ROLE_RANK[s.role] for s in specs]
    if ranks != sorted(ranks):
        errors.append(
            "methods out of order: "
            + " -> ".join(f"{s.name}({s.role.value})" for s in specs)
            + "; the order is transform, smoothing, observer, solver"
        )
    for role in (Role.TRANSFORM, Role.SMOOTHING, Role.SOLVER):
        found = [s.name for s in specs if s.role is role]
        if len(found) > 1:
            errors.append(f"at most one {role.value}: {found}")
    for i, s in enumerate(specs):
        if s.quantizes and i + 1 < len(specs):
            errors.append(
                f"{s.name} already writes quantized weights; {[t.name for t in specs[i + 1 :]]} after it would "
                "requantize them"
            )
    return errors
