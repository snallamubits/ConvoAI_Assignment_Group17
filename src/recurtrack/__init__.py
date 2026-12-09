"""RecurTrack: a task-oriented conversational assistant that finds recurring charges.

Package layout (one owner per sub-package, see docs/07_contribution_matrix.md):

* ``recurtrack.schemas``   shared data contracts used by every module (scaffold)
* ``recurtrack.nlu``       M1: hybrid NLP + LLM understanding
* ``recurtrack.detection`` M2: statement ingestion and recurring-charge detection
* ``recurtrack.dialogue``  M3: dialogue state, policies, corrections, persistence
* ``recurtrack.llm`` / ``recurtrack.ui`` / ``recurtrack.config``  M4: providers, UI, integration
"""

__version__ = "0.1.0"
