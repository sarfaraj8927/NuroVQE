import RequestProject.Audit.ExperimentProtocol
import RequestProject.Audit.Redesign
import RequestProject.Audit.ReportedNumbers
import RequestProject.Audit.HaarFidelity
import RequestProject.Audit.Expressibility
import RequestProject.Audit.Concentration
import RequestProject.Audit.Reachability
import RequestProject.Audit.RewardSign
import RequestProject.Audit.ParameterShift
import RequestProject.Audit.SurvivalProbability
import RequestProject.Audit.Variational
import RequestProject.Audit.CircuitAlgebra

/-!
# Machine-checked audit of the NeuroVQE drafts

Each module checks one mathematical claim of the manuscripts: either confirming it, or
exhibiting the precise way in which it fails.  See `ERRATA.md` for the plain-language
report and `PROPOSAL.md` for the corrected summit proposal.
-/
