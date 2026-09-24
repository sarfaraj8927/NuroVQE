import RequestProject.Audit
import RequestProject.Theory.Foundations

/-!
# Index of the machine-checked theory of the NeuroVQE manuscript

Importing this module brings into scope every formal result quoted in the manuscript
(`MANUSCRIPT.tex` / `MANUSCRIPT.pdf`); Supplementary Table S1 of the manuscript gives the
correspondence between its numbered propositions and the names below.

* Variational objective: `NeuroVQE.variational_principle`,
  `NeuroVQE.vqe_objective_lower_bound`, `NeuroVQE.cnot_mem_unitaryGroup`,
  `NeuroVQE.cnot_det`.
* Gradients: `NeuroVQE.zRot_expectation_trig_form`, `NeuroVQE.parameter_shift_rule`.
* Survival factor: `NeuroVQE.survival_mem_Icc`,
  `NeuroVQE.survival_neg_of_error_rate_gt_one`, `NeuroVQE.survival_antitone_subset`.
* Noise bias: `NeuroVQE.Redesign.depolarizing_bias`,
  `NeuroVQE.Redesign.depolarizing_bias_antitone`,
  `NeuroVQE.Redesign.depolarizing_bias_gap`.
* Selection rule and reward: `NeuroVQE.Experiment.constrainedDominates_irrefl`,
  `NeuroVQE.Experiment.constrainedDominates_trans`,
  `NeuroVQE.Experiment.paretoDominates_false_of_lt_cost`,
  `NeuroVQE.Redesign.reward_feasible_beats_infeasible`,
  `NeuroVQE.Redesign.reward_feasible_ranks_by_cost`,
  `NeuroVQE.Redesign.reward_infeasible_ranks_by_error`.
* Expressibility and the Haar reference: `NeuroVQE.haar_density_normalized`,
  `NeuroVQE.Experiment.haar_bin_probability`, `NeuroVQE.exprDeficit_strictAnti`.
* Budget, reachability and sample complexity: `NeuroVQE.card_action_sequences`,
  `NeuroVQE.accuracy_floor_of_finite_horizon`,
  `NeuroVQE.Redesign.attainable_error_antitone`, `NeuroVQE.Redesign.target_persists`,
  `NeuroVQE.Experiment.hoeffding_episodes_suffice`,
  `NeuroVQE.curriculum_geometric_sum`.
* Amortisation: `NeuroVQE.Redesign.amortised_crossover`.
-/
