# Source and analysis mapping

The clinical engine is derived from MedAgentSim and retains its CC BY-NC-SA 4.0 license. `engine_manifest.json` identifies the included modules. Prompts, actions, scoring and memory are implemented in `medsim/clinical/`.

`results/inputs/source_manifest.json` identifies every published statistical input by relative path and hash. MDT inputs contain the three Qwen-primary arms, including the Kimi consultant, with a separate GLM-5 primary comparison. Input values use the scoring definitions in `results/README.md`.

The data package preserves source identifiers, case mappings and trajectory linkage. Clinical scores and actions are retained; published utility is computed with the configured action budget.

Eleven original case identifiers in the update and backward-transfer experiments do not map to the released 700-case dataset. This discrepancy does not affect the reproduction of the reported aggregate results using the frozen statistical inputs.

The frozen statistical inputs in `results/inputs/` serve as the basis for reproducing the reported paper results. The process trajectories released on Kaggle were compiled separately and may contain some differences. For reproducing the paper results, the GitHub repository takes precedence.
