# Creating GitHub issues

PeopleGator issues describe **what should change and how the result will be verified**. Start from a brief explanation in ordinary language; an AI assistant can inspect the repository, ask for essential missing details and prepare the issue.

## From an idea to an issue

1. **Describe the request.** Explain the problem or desired result in your own words. Add a sample document, error, XML fragment or expected output when useful.
2. **Investigate.** The AI assistant searches existing open and closed issues/PRs and [TODO.md](TODO.md), reads [AGENTS.md](../AGENTS.md) and the relevant processing, architecture and output-format docs, and inspects affected code and tests. For changes to domain data, interfaces or processing stages, [trace the existing data and contracts](#data-ownership-and-lifecycle) before drafting requirements.
3. **Clarify material decisions before deciding.** If behavior, scope, defaults, validation/error handling, compatibility, stored data or an API contract is not established by the request or repository, ask the requester concise, focused questions. Do not guess. Resolve details already settled by the code or documentation without asking.
4. **Draft the issue.** Use the sections below and the [change-request template](../.github/ISSUE_TEMPLATE/change_request.md). Separate verified current behavior, approved requirements, unapproved proposals and unresolved decisions. Apply the requirement-origin rule below.
5. **Review and publish.** Audit requirement origins before creating or updating an issue, including immediate publication requests. Let the requester review the proposed title and body unless explicitly asked to publish immediately. If immediate publication was requested despite unresolved material decisions, publish a `[Draft]` issue with visible open questions. Otherwise clarify those decisions before publishing a ready issue. Reuse or refine an existing issue when it covers the request.
6. **Implement later.** Ordinary implementation starts on an issue-specific branch based on `develop` and finishes with a tested pull request targeting `develop`, following [AGENTS.md](../AGENTS.md). For the dedicated preparation issue, branch convention and promotion PR, see the [release workflow](RELEASE_WORKFLOW.md).

A `[Draft]` issue must identify the outstanding decisions in an **Open questions / decisions** section. Update that same issue with the requester's answers before removing `[Draft]`; do not start implementation while material decisions remain open.

**Implementation readiness:** Before assigning an issue to a coding agent, confirm that its intended outcome, scope, acceptance criteria and required decisions are clear enough to implement and verify. The agent should refine an issue with material open questions before beginning work, then follow the [implementation workflow](../AGENTS.md#github-development-workflow).

## Requirement origins and pre-publication audit

Every implementation requirement, scope item and acceptance criterion must be traceable to an explicit requester instruction, a verified existing project contract applicable to the task, or a specific proposal explicitly approved by the requester. A prior assistant recommendation, an unreviewed draft or a general request to create or publish an issue does not approve additional requirements. Verified current behavior is evidence, not automatic approval to change it.

Before publishing **or updating** an issue, compare each requirement, scope item and acceptance criterion with the original request, applicable verified contracts and approved decisions. Remove unsupported additions or label them separately as unapproved proposals outside implementation scope; ask for explicit approval before including them as requirements. An optional enhancement does not make an otherwise ready issue a Draft, but an unresolved material decision needed for implementation does. Immediate publication does not waive this audit or Draft handling. Keep the review proportionate; no mandatory provenance table or additional approval metadata is required.

Observed differences between identifiers in code, placeholders, examples, configuration or external API schemas are facts to investigate, not proof of an applicable semantic contract. For each material compatibility decision, identify the actual contract requiring the transformation or the requester's explicit approval. An agent-authored issue, later PR description, test or review cannot circularly establish authorization; approval of a test or a narrow correction does not retroactively approve its underlying unrelated policy. If no applicable contract or approval exists, describe the discrepancy and ask before making a mapping, exception, identifier rewrite or fallback a requirement.

## Data ownership and lifecycle

Identify the existing components, models and interfaces responsible for the requested functionality. Trace affected data through processing stages, callers and serialization or API boundaries. Identify where the information belongs and how it is represented, who creates, updates and consumes it, and when those operations occur. Follow the real reads and writes to distinguish domain state from a representation used for transport or serialization.

Record only the material ownership, representation, lifecycle and contract decisions in the issue, and cite the requester instruction, applicable verified contract or explicitly approved proposal behind each one. Use established conventions for ordinary implementation details. Use the [material-decision guidance](#when-to-ask-rather-than-assume) when the trace reveals a decision the existing contracts leave open.

## Superseded requirements

The latest explicit requester decision supersedes conflicting earlier instructions, issue wording, acceptance criteria and proposals. Apply the decision in full, including its negative constraints; do not infer exceptions or treat rejection of a mechanism as approval to move or rename it.

When a clarification changes the approved requirement, update the authoritative issue and reconcile affected scope, acceptance criteria, tests, documentation and PR instructions before continuing the affected implementation. Remove obsolete requirements and tests that assert a rejected design; retain meaningful coverage of behavior that remains approved. If the conflict is materially unresolved, ask a focused question rather than choosing an interpretation. A passing test, earlier review approval or agent-authored acceptance criterion does not override the requester's latest decision.

## When to ask rather than assume

A decision is **material** when different reasonable answers would change the expected result or scope, a default or failure policy, a compatibility requirement, stored data, or an interface/API contract. Clarify it with the requester **before choosing an implementation**. Existing, verified applicable contracts and behavior-preserving implementation choices can resolve ordinary details without another question. Do not interpret general simplicity, reuse or efficiency guidance as approval for additional behavior. Unrequested optimizations, caching/memoization (including operation-local state to avoid API requests), deduplication, batching, validation, restrictions, defaults, fallback/recovery or other behavior changes require explicit approval unless already required by the requester or an applicable verified contract.

| Situation | Required action |
| --- | --- |
| It is unclear whether ambiguous matches should link to an existing identity or remain unmatched. | Ask which behavior is intended; do not invent a matching rule. |
| A proposed change would add a default, new validation failure, persistence field or compatibility behavior not requested or documented. | Ask whether that behavior is wanted; do not silently expand the issue. |
| Existing code and documentation unambiguously define the relevant engine interface or file/path convention. | Follow that contract without asking the requester to repeat it. |
| The choice is only an internal name, a data structure for an approved operation or an existing model method with identical semantics. | Choose the simplest behavior-preserving approach without unnecessary questions. |
| Suppressing repeated external lookups within an otherwise approved operation. | Establish authorization to change request frequency before adding suppression. Once it is approved, choosing a local collection is a routine implementation detail. |

If a material question arises **during implementation**, follow [the agent instructions](../AGENTS.md#before-implementation): stop the affected work, obtain the decision, and update the issue before continuing. Distinguish necessary in-scope corrections (explain them in the PR) from prerequisite defects that require material scope expansion (report and obtain approval first) and optional adjacent improvements (leave out unless approved). Review the final diff against approved requirements and disclose additional changes and unresolved decisions.

## Implementing an existing issue with Codex CLI

Start `codex` normally from the **root of your existing PeopleGator checkout**, then give it only:

```text
Implement LIBCAS/PeopleGator issue #N
```

The root [`AGENTS.md`](../AGENTS.md) instructs the agent to create and work exclusively in **its own temporary remote clone**, push the implementation branch, open a PR against `develop` and delete the clone **only after safe handoff**. You do not need to describe branching, sandbox or cleanup steps in every prompt, and should not use `codex --worktree` for this workflow. For permission prompts, review iterations, operating-system portability and safe cleanup, see [Temporary clones for coding agents](AGENT_TEMP_CLONES.md). This applies to **implementation**; issue drafting remains a separate workflow.

## What a complete issue contains

| Section | What to include |
| --- | --- |
| **Summary** | The requested change and its purpose in a few sentences. |
| **Problem / current behavior** | What happens today, with reproduction steps for bugs or links to relevant code. |
| **Intended behavior** | What should happen after the change; include input/output examples where helpful. |
| **Scope** | What must change, the responsible components, the behavior and contracts to preserve, and relevant boundaries, exclusions and dependencies. |
| **Material architecture decisions** | When applicable, affected data ownership, representation, lifecycle, consumers and preserved contracts, with the origin of each material decision. |
| **Acceptance criteria** | Short, testable checkboxes describing observable results and edge cases. |
| **Validation plan** | Proposed checks from [TESTING.md](TESTING.md), especially synthetic fixtures and ALTO/PAGE XML assertions. |
| **Related work** | Relevant issues/PRs and dependencies, when applicable. |
| **Open questions / decisions** | Unresolved material decisions and separately identified unapproved proposals, when applicable; required for a `[Draft]` issue. |

Focus technical detail where it matters: image regions and face coordinates; OCR/caption context; proposed versus matched identities; ALTO/PAGE XML contracts; engine configuration; and PeopleGatorApp API interactions. Include DocAPI-related details only when the request concerns that integration.

Give each implementation issue a focused, coherent scope that can be verified independently. For larger work, use linked issues with clear responsibilities, boundaries and dependencies. Separate model changes, processing changes, persistence, external API integration and architectural refactoring when they can be implemented independently. Group them only when the approved outcome requires them to be implemented together. Preserve established contracts needed by later work and leave speculative preparation and future implementation outside the issue.

Prefer extending existing functionality when it is sufficient. Prescribe a new mechanism or abstraction only when its necessity is demonstrated and it has the required authorization. Specify material architectural decisions and leave routine details to the simplest behavior-preserving implementation.

Keep acceptance criteria and validation proportional to the outcome. Derive criteria from approved requirements and describe observable results. Verify the relevant scope boundaries, preserved behavior and contracts. A small bug may need only a few paragraphs and checkboxes. An XML format or matching change needs a more precise contract.

## AI-assisted issue writing

A reusable instruction for a GitHub-connected assistant:

```text
Create or refine a GitHub issue for LIBCAS/PeopleGator from this description:

<describe the change in ordinary language>

Follow docs/ISSUE_WORKFLOW.md and AGENTS.md. Search related issues/PRs
and inspect relevant code and documentation. Identify verified behavior,
the expected result, scope, acceptance criteria, and processing tests.
Trace every requirement, scope item and acceptance criterion to my explicit
instructions, a verified applicable project contract or a proposal I explicitly
approved. Do not guess or add unrequested optimizations or other behavior.
Ask focused questions about material decisions; keep unapproved optional
proposals outside implementation scope. Audit requirement origins before
creating or updating the issue, even if I request immediate publication.
Otherwise draft it for my review. Publish when I approve or explicitly request
publication; if material decisions remain open and I request publication, use
[Draft] and list the open questions.
```

An AI agent should:

- Prefer refining a relevant existing issue over creating a duplicate; preserve its original goal and discussion.
- Explain current behavior only when supported by code, tests or another cited source. Distinguish verified facts, explicit requirements, proposals and open questions.
- Ask the requester about unresolved material decisions (for example person matching, confidence, model choice, coordinates, XML compatibility, error policy or API contracts) instead of assuming the answer.
- Propose labels and priority only when supported by existing repository labels and user instructions.

**Issue preparation and implementation are separate steps.** Drafting or creating an issue does not change code. Tests and actual results belong in the implementation PR.
