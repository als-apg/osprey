"""Assertions against the parsed `.github/workflows/docs.yml`: the rules that
keep a publish from destroying the published site, and the token's privilege.

1. **Fail-closed.** No step carries ``continue-on-error`` and no ``run:``
   contains ``|| true``. Publishing is destructive — the deployed tree replaces
   gh-pages wholesale — so a swallowed failure can delete every published
   version. It must abort the job instead.
2. **Everything that touches the deployment tree is gated** on
   ``steps.plan.outputs.deploy == 'true'``. The helper decides once whether this
   ref deploys at all; no step may act on its own opinion.
3. **``--allow-empty-site`` is only ever passed conditionally**, from the
   first-deploy probe. Passing it unconditionally would let a failed fetch of
   the existing site publish an empty tree.
4. **The first-deploy probe fails closed.** ``git ls-remote --exit-code``
   distinguishes "no gh-pages branch" (status 2) from any other failure, and
   only that one arm may set ``first_deploy=true``. Any other status exits with
   it, because ``--allow-empty-site`` on a merely-unreachable remote publishes
   a tree containing this build alone and deletes every other version.
5. **Deploying runs are serialised, pull requests are not**, via the
   ``docs-${{ ... }}`` concurrency group, and a deploy that has started is
   never cancelled: the tree replaces gh-pages wholesale, so two interleaved
   deploys lose a version and a cancelled one leaves it half-written.
6. **Least privilege.** The workflow token is read-only and only the job that
   publishes holds ``contents: write``.

Everything loads docs.yml with ``yaml.safe_load`` and asserts against the parsed
structure, so re-flowing YAML style cannot fool a check.

Every positive assertion is paired with a mutation test: a fresh, in-memory
copy of the parsed workflow reintroduces exactly the bug the assertion exists to
catch, and the same assertion must then fail. docs.yml itself is never edited.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_YML = REPO_ROOT / ".github" / "workflows" / "docs.yml"

BUILD_JOB = "build"

FETCH_STEP = "Fetch published site"
STAGE_STEP = "Stage deployment tree"
DEPLOY_STEP = "Deploy to GitHub Pages"

DEPLOY_ACTION = "peaceiris/actions-gh-pages"


#: The probe that distinguishes "no gh-pages branch" from any other failure.
LS_REMOTE_PROBE = "git ls-remote --exit-code"
#: `git ls-remote --exit-code` exits 2 when the ref is simply absent.
MISSING_BRANCH_ARM = "2)"
CATCH_ALL_ARM = "*)"
FIRST_DEPLOY_TRUE = 'echo "first_deploy=true" >> "$GITHUB_OUTPUT"'
RETHROW = 'exit "$rc"'

#: The single gate every deployment-touching step must carry.
DEPLOY_GATE = "steps.plan.outputs.deploy == 'true'"
#: Substrings in a ``run:`` that mean the step handles the publishable tree.
STAGING_TOKENS = ("deployment", "gh-pages-existing")

#: Exact strings — the concurrency behaviour is the assertion, not an
#: approximation of it. Pull requests key on ``github.run_id`` so they get a
#: group per run; everything else collapses onto ``docs-deploy``.
CONCURRENCY_GROUP = "docs-${{ github.event_name == 'pull_request' && github.run_id || 'deploy' }}"

ALLOW_EMPTY_FLAG = "--allow-empty-site"
#: The fetch step's probe result reaches the stage step through ``env:``; the
#: flag is added only on the branch that reads it as a first deploy.
FIRST_DEPLOY_ENV = "FIRST_DEPLOY"
FIRST_DEPLOY_EXPR = "${{ steps.pages.outputs.first_deploy }}"
ALLOW_EMPTY_GUARD = 'if [ "$FIRST_DEPLOY" = "true" ]; then allow_empty=(--allow-empty-site); fi'

FORBIDDEN_SWALLOW = "|| true"
CONTINUE_ON_ERROR = "continue-on-error"


def _load_workflow() -> dict[str, Any]:
    loaded = yaml.safe_load(DOCS_YML.read_text())
    assert loaded is not None, f"{DOCS_YML} parsed to None"
    return loaded


@pytest.fixture()
def workflow() -> dict[str, Any]:
    return _load_workflow()


def _job(wf: dict[str, Any]) -> dict[str, Any]:
    return wf["jobs"][BUILD_JOB]


def _steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    return _job(wf)["steps"]


def _index_of_named_step(wf: dict[str, Any], step_name: str) -> int:
    for index, step in enumerate(_steps(wf)):
        if step.get("name") == step_name:
            return index
    raise AssertionError(f"job '{BUILD_JOB}' has no step named '{step_name}'")


def _find_named_step(wf: dict[str, Any], step_name: str) -> dict[str, Any]:
    return _steps(wf)[_index_of_named_step(wf, step_name)]


def _run_texts(wf: dict[str, Any]) -> list[str]:
    return [str(step["run"]) for step in _steps(wf) if "run" in step]


# ---------------------------------------------------------------------------
# (1) fail-closed: nothing swallows a failure
# ---------------------------------------------------------------------------


def _assert_fails_closed(wf: dict[str, Any]) -> None:
    assert CONTINUE_ON_ERROR not in _job(wf), "the job itself must not continue on error"
    for step in _steps(wf):
        assert CONTINUE_ON_ERROR not in step, f"step {step.get('name')!r} swallows its own failure"
    for run in _run_texts(wf):
        assert FORBIDDEN_SWALLOW not in run, "'|| true' hides a failure that must abort the job"


def test_no_step_swallows_failures(workflow: dict[str, Any]) -> None:
    _assert_fails_closed(workflow)


def test_no_step_swallows_failures__mutation_adds_continue_on_error() -> None:
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, FETCH_STEP)[CONTINUE_ON_ERROR] = True
    with pytest.raises(AssertionError):
        _assert_fails_closed(mutated)


def test_no_step_swallows_failures__mutation_adds_or_true() -> None:
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FETCH_STEP)
    step["run"] = step["run"].replace("set -e", "set -e || true")
    with pytest.raises(AssertionError):
        _assert_fails_closed(mutated)


# ---------------------------------------------------------------------------
# (2) every deployment-touching step is gated on the planned decision
# ---------------------------------------------------------------------------


def _deployment_touching_steps(wf: dict[str, Any]) -> list[dict[str, Any]]:
    touching = []
    for step in _steps(wf):
        run = str(step.get("run", ""))
        uses = str(step.get("uses", ""))
        if any(token in run for token in STAGING_TOKENS) or uses.startswith(DEPLOY_ACTION):
            touching.append(step)
    return touching


def _assert_deployment_steps_are_gated(wf: dict[str, Any]) -> None:
    touching = _deployment_touching_steps(wf)
    # Under-discovery would make this vacuously true: fetch, stage, versions and
    # the deploy action are the four that must be found.
    assert len(touching) == 4, (
        f"expected 4 deployment-touching steps, found {[s.get('name') for s in touching]}"
    )
    for step in touching:
        assert DEPLOY_GATE in str(step.get("if", "")), (
            f"step {step.get('name')!r} touches the deployment tree without the deploy gate"
        )


def test_deployment_steps_are_gated_on_the_plan(workflow: dict[str, Any]) -> None:
    _assert_deployment_steps_are_gated(workflow)


def test_deployment_steps_are_gated_on_the_plan__mutation_drops_one_gate() -> None:
    """Dropping a single ``if:`` must fail — a pull request would then publish."""
    mutated = copy.deepcopy(_load_workflow())
    del _find_named_step(mutated, STAGE_STEP)["if"]
    with pytest.raises(AssertionError):
        _assert_deployment_steps_are_gated(mutated)


def test_deployment_steps_are_gated_on_the_plan__mutation_weakens_one_gate() -> None:
    """Replacing the gate with the old hand-rolled ref test must fail too: the
    helper is the only thing allowed to decide whether a ref deploys."""
    mutated = copy.deepcopy(_load_workflow())
    _find_named_step(mutated, DEPLOY_STEP)["if"] = "github.ref == 'refs/heads/main'"
    with pytest.raises(AssertionError):
        _assert_deployment_steps_are_gated(mutated)


# ---------------------------------------------------------------------------
# (3) --allow-empty-site is only ever passed conditionally
# ---------------------------------------------------------------------------


def _assert_allow_empty_is_conditional(wf: dict[str, Any]) -> None:
    joined = "\n".join(_run_texts(wf))
    flag_uses = joined.count(ALLOW_EMPTY_FLAG)
    guarded_uses = joined.count(ALLOW_EMPTY_GUARD)
    assert guarded_uses == 1, f"expected exactly one guarded use, found {guarded_uses}"
    guarded = next(s for s in _steps(wf) if ALLOW_EMPTY_GUARD in str(s.get("run", "")))
    assert (guarded.get("env") or {}).get(FIRST_DEPLOY_ENV) == FIRST_DEPLOY_EXPR, (
        f"the guard must read {FIRST_DEPLOY_ENV} from {FIRST_DEPLOY_EXPR}"
    )
    # The guard itself contains the flag once, so the counts must agree.
    assert flag_uses == guarded_uses, (
        f"{ALLOW_EMPTY_FLAG} appears {flag_uses} times but only {guarded_uses} are guarded"
    )


def test_allow_empty_site_is_only_passed_on_a_first_deploy(workflow: dict[str, Any]) -> None:
    _assert_allow_empty_is_conditional(workflow)


def test_allow_empty_site_is_only_passed_on_a_first_deploy__mutation_adds_bare_flag() -> None:
    """An unconditional flag would let a failed site fetch publish an empty
    tree, wiping every version already online."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, STAGE_STEP)
    step["run"] = step["run"] + f" {ALLOW_EMPTY_FLAG}"
    with pytest.raises(AssertionError):
        _assert_allow_empty_is_conditional(mutated)


# ---------------------------------------------------------------------------
# (4) the first-deploy probe fails closed
# ---------------------------------------------------------------------------


def _assert_fetch_fails_closed(wf: dict[str, Any]) -> None:
    """Only a genuinely absent gh-pages branch may claim a first deploy.

    The arms are located by slicing the ``run:`` text on the ``2)`` and ``*)``
    case labels rather than by parsing shell: the check is about which arm one
    literal line sits in, and a two-index slice says that far more legibly than
    any tokenizer would.
    """
    run = str(_find_named_step(wf, FETCH_STEP)["run"])
    assert LS_REMOTE_PROBE in run, (
        f"the probe must be `{LS_REMOTE_PROBE}`; without --exit-code a missing "
        "branch is indistinguishable from a reachable empty one"
    )

    missing_at = run.find(MISSING_BRANCH_ARM)
    assert missing_at != -1, f"no '{MISSING_BRANCH_ARM}' case arm for a missing branch"
    catch_all_at = run.find(CATCH_ALL_ARM, missing_at)
    assert catch_all_at != -1, f"no '{CATCH_ALL_ARM}' case arm after '{MISSING_BRANCH_ARM}'"
    missing_arm = run[missing_at:catch_all_at]
    catch_all = run[catch_all_at:]

    assert run.count(FIRST_DEPLOY_TRUE) == 1, (
        "exactly one line may announce a first deploy; a second one elsewhere "
        "would let some other failure publish an empty site"
    )
    assert FIRST_DEPLOY_TRUE in missing_arm, (
        f"the first-deploy announcement must sit in the '{MISSING_BRANCH_ARM}' arm"
    )
    assert RETHROW in catch_all, (
        f"the '{CATCH_ALL_ARM}' arm must `{RETHROW}` rather than guess whether the site exists"
    )


def test_fetch_step_treats_only_a_missing_branch_as_a_first_deploy(
    workflow: dict[str, Any],
) -> None:
    _assert_fetch_fails_closed(workflow)


def test_fetch_step_treats_only_a_missing_branch_as_a_first_deploy__mutation_opens_catch_all() -> (
    None
):
    """Turning the catch-all into a first deploy is the destructive bug: a
    network or auth blip would publish a site holding this build alone."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FETCH_STEP)
    run = str(step["run"])
    step["run"] = run[: run.find(CATCH_ALL_ARM)] + f"*)\n    {FIRST_DEPLOY_TRUE}\n    ;;\nesac\n"
    with pytest.raises(AssertionError):
        _assert_fetch_fails_closed(mutated)


def test_fetch_step_treats_only_a_missing_branch_as_a_first_deploy__mutation_drops_exit_code() -> (
    None
):
    """Without ``--exit-code`` the probe reports success for a branch that is
    not there, and the run proceeds to clone something that does not exist."""
    mutated = copy.deepcopy(_load_workflow())
    step = _find_named_step(mutated, FETCH_STEP)
    step["run"] = str(step["run"]).replace(LS_REMOTE_PROBE, "git ls-remote")
    with pytest.raises(AssertionError):
        _assert_fetch_fails_closed(mutated)


# ---------------------------------------------------------------------------
# (5) deploying runs serialise; pull requests get a group per run
# ---------------------------------------------------------------------------


def _assert_concurrency(wf: dict[str, Any]) -> None:
    concurrency = wf["concurrency"]
    assert concurrency["group"] == CONCURRENCY_GROUP, (
        "pull requests must key on github.run_id so they never queue behind a deploy"
    )
    assert concurrency["cancel-in-progress"] is False, (
        "a deploy that has started must always finish; cancelling it mid-push "
        "can leave gh-pages half-written"
    )


def test_concurrency_separates_pull_requests_from_deploys(workflow: dict[str, Any]) -> None:
    _assert_concurrency(workflow)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        # The old ``"pages"`` group put PR builds in the deploy queue.
        pytest.param("group", "pages", id="shares-one-group"),
        pytest.param("cancel-in-progress", True, id="flips-cancel"),
    ],
)
def test_concurrency_separates_pull_requests_from_deploys__mutation_is_refused(
    key: str, value: Any
) -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["concurrency"][key] = value
    with pytest.raises(AssertionError):
        _assert_concurrency(mutated)


# ---------------------------------------------------------------------------
# Least privilege: only the job that publishes to gh-pages can write
# ---------------------------------------------------------------------------


def _write_scopes(wf: dict[str, Any]) -> dict[str, set[str]]:
    """``{job: write scopes}`` for each job of *wf* that holds any."""
    return {
        name: scopes
        for name, job in wf["jobs"].items()
        if (scopes := {s for s, v in (job.get("permissions") or {}).items() if v == "write"})
    }


def _publishing_jobs(wf: dict[str, Any]) -> set[str]:
    return {
        name
        for name, job in wf["jobs"].items()
        if any(str(step.get("uses", "")).startswith(DEPLOY_ACTION) for step in job["steps"])
    }


def test_only_the_publishing_job_can_write(workflow: dict[str, Any]) -> None:
    """The workflow token is read-only; the job that pushes the site to gh-pages
    holds ``contents: write`` and nothing more, and no other job writes."""
    assert workflow.get("permissions") == {"contents": "read"}, (
        f"docs.yml grants {workflow.get('permissions')} at workflow level"
    )
    publishing = _publishing_jobs(workflow)
    assert publishing, "no job runs the gh-pages deploy action; this check is stale"
    assert _write_scopes(workflow) == dict.fromkeys(publishing, {"contents"}), (
        f"write scopes: {_write_scopes(workflow)}"
    )


def test_only_the_publishing_job_can_write__mutation_workflow_level_write() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["permissions"] = {"contents": "write"}
    with pytest.raises(AssertionError, match="at workflow level"):
        test_only_the_publishing_job_can_write(mutated)


def test_only_the_publishing_job_can_write__mutation_a_second_job_writes() -> None:
    mutated = copy.deepcopy(_load_workflow())
    mutated["jobs"]["lint"] = {"permissions": {"contents": "write"}, "steps": []}
    with pytest.raises(AssertionError, match="write scopes"):
        test_only_the_publishing_job_can_write(mutated)
