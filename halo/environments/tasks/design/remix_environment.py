"""``design_remix``: a per-episode design graph read through ``find`` and ``inspect`` within a call budget.

The graph travels in episode context (``context_fields: design expected budget``), never in the prompt. Rows that also
ask for an entrance animation add ``expected_animations`` to the context fields, and rows that stage a parallax scene
add ``expected_scene``.
"""

from halo.environments.episodes.episode_keys import CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tasks.design.remix_task import (
    BUDGET_EXHAUSTED,
    MAX_TURNS,
    SYSTEM_PROMPT,
    as_json,
    grade,
    reply_to_find,
    reply_to_inspect,
)
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter


def episode_task(context):
    """(design, expected, budget) from episode context."""
    context = context or {}
    budget = context.get("budget")
    return as_json(context["design"]), as_json(context["expected"]), None if budget is None else int(budget)


class DesignRemixEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = MAX_TURNS
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0  # tool use itself earns nothing
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(self, system_prompt=SYSTEM_PROMPT, **kwargs):
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name="find",
                description="List the text elements whose text contains the given text (case-insensitive).",
                parameters=[ToolParameter("text", "string", "Text to look for")],
                handler=self.find,
            )
        )
        registry.register(
            NativeTool(
                name="inspect",
                description="Read one element's attributes and its edges to neighbouring elements.",
                parameters=[ToolParameter("id", "string", "An element ID")],
                handler=self.inspect,
            )
        )
        super().__init__(tool_registry=registry, system_prompt=system_prompt, **kwargs)

    def _count_call(self):
        # Call counts belong to the episode: concurrent rollouts never share them.
        trajectory = self.active_trajectory()
        design, _, budget = episode_task(trajectory.info.get(CONTEXT_KEY))
        calls = trajectory.info["tool_calls_made"] = trajectory.info.get("tool_calls_made", 0) + 1
        return design, budget is not None and calls > budget

    def find(self, text):
        design, over = self._count_call()
        if over:
            return BUDGET_EXHAUSTED
        return reply_to_find(design, text)

    def inspect(self, id):  # noqa: A002 - the tool's parameter name
        design, over = self._count_call()
        if over:
            return BUDGET_EXHAUSTED
        return reply_to_inspect(design, id)

    def _grade(self, trajectory):
        context = trajectory.info.get(CONTEXT_KEY)
        design, expected, budget = episode_task(context)
        return grade(
            self._final_answer(trajectory),
            trajectory.info.get("tool_calls_made", 0),
            design,
            expected,
            budget,
            (context or {}).get("expected_animations"),  # None on a row that asks for no animation
            (context or {}).get("expected_scene"),  # None on a row that asks for no scene
        )

    def _grade_episode(self, trajectory, context=None):
        return EpisodeGrade(self._grade(trajectory)["reward"])

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        g = self._grade(trajectory)
        for key in ("answerable", "abstained", "over_budget", "valid", "right_targets"):
            metrics[f"outcome/{key}"] = float(g[key])
        if g["animated"]:
            for key in ("edits_correct", "animation_valid", "animation_correct"):
                metrics[f"outcome/{key}"] = float(g[key])
        if g["staged"]:
            for key in ("edits_correct", "scene_valid", "scene_correct"):
                metrics[f"outcome/{key}"] = float(g[key])
        metrics["episode/tool_calls"] = float(trajectory.info.get("tool_calls_made", 0))
        return metrics
