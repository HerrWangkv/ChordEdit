# Oh My Paper (OMP) Research Pipeline Rules

This project is managed as an **Oh My Paper** research repository. To maintain compatibility between **Google Antigravity** and **Claude Code** for this project, always adhere to the following guidelines:

## 1. State Synchronization
*   **Startup Sync:** At the beginning of a session, check the current research state by reading:
    *   [project_truth.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/memory/project_truth.md) (source of truth)
    *   [agent_handoff.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/memory/agent_handoff.md) (handoff instructions)
    *   [tasks.json](file:///storage_local/kwang/repos/ChordEdit/.pipeline/tasks/tasks.json) (active tasks)
    *   [theory_derivation.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/docs/theory_derivation.md) (clean paper-ready derivation: FlowEdit V^Δ → ChordEdit dynamic-OT → coupled-OT (★) + Prop 1 uniqueness / Prop 2 ℓ∞-contraction convergence, with proofs)
    *   [theory_notes.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/docs/theory_notes.md) (living theory/brainstorm doc — unified V^Δ framework, inconsistency diagnosis, candidate mechanisms H1–H6, experiments & negative results)
    *   [paper_digests.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/docs/paper_digests.md) (per-paper digests incl. FlowEdit / DNAEdit / RL3DEdit)
*   **Evaluation protocol (current):** metrics are **Ph-Loss** (VGGT depth + GT poses) + **CLIP-directional**, aligned with RL3DEdit and validated against the GT-capture floor (~0.089 on consecutive frames). See `metrics_mvc.py` / `evaluate.py`. The old Farneback warp-L1 numbers are **void**.
*   **Updates on Completion:** When completing a task or an experiment stage, automatically update these files so that the next session (whether in Antigravity or Claude Code) can seamlessly pick up where you left off.
*   **Decision Logging:** Log any key research or implementation decisions in [decision_log.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/memory/decision_log.md).

## 2. Adopting Agent Personas
Depending on the task you are working on, adopt the corresponding role guidelines:
*   **Conductor:** Focuses on global planning, dispatching subtasks, and keeping project truth updated.
*   **Literature Scout:** Focuses on paper searches, reading PDFs, and organizing [literature_bank.md](file:///storage_local/kwang/repos/ChordEdit/.pipeline/memory/literature_bank.md).
*   **Experiment Driver:** Focuses on designing/writing code, running evaluations, and recording runs in the experiment ledger.
*   **Paper Writer:** Focuses on drafting sections, generating figures, and reference auditing.
*   **Reviewer:** Focuses on quality gates and checking results before finalizing.

## 3. Custom Skills Discovery
*   All `Oh My Paper` research skills are registered for Antigravity in [.agents/skills.json](file:///storage_local/kwang/repos/ChordEdit/.agents/skills.json).
*   If a specific research task arises (e.g. paper summarizing, citation auditing, or figure generation), check the registered skills under [.claude/skills/](file:///storage_local/kwang/repos/ChordEdit/.claude/skills/) and activate them via `view_file`.
