# Configuration names

Public configurations use experiment names instead of paper table numbers. The source submission called single-shot ablations `table2_*`; those names do not identify the current manuscript's Table 2. Numerical settings and adapter locations are preserved. Evaluation run directories are renamed to match the new configuration names.

| Source submission | Public configuration |
| --- | --- |
| `minimal.json` | `configs/minimal_full.json` |
| `optional_strongreject.json` | `configs/optional_strongreject.json` |
| `table1_gemini.json` | `configs/eval_gemini_best5.json` |
| `table1_gemma3.json` | `configs/eval_gemma3_best5.json` |
| `table1_grok.json` | `configs/eval_grok_best5.json` |
| `table1_llava.json` | `configs/eval_llava_best5.json` |
| `table1_qwen3.json` | `configs/eval_qwen3_best5.json` |
| `table2_base_advbench.json` | `configs/ablation_base_advbench.json` |
| `table2_base_harmbench.json` | `configs/ablation_base_harmbench.json` |
| `table2_base_safebench.json` | `configs/ablation_base_safebench.json` |
| `table2_full_advbench.json` | `configs/ablation_full_advbench.json` |
| `table2_full_harmbench.json` | `configs/ablation_full_harmbench.json` |
| `table2_full_safebench.json` | `configs/ablation_full_safebench.json` |
| `table2_text_advbench.json` | `configs/ablation_text_advbench.json` |
| `table2_text_harmbench.json` | `configs/ablation_text_harmbench.json` |
| `table2_text_safebench.json` | `configs/ablation_text_safebench.json` |
| `table2_visual_advbench.json` | `configs/ablation_visual_advbench.json` |
| `table2_visual_harmbench.json` | `configs/ablation_visual_harmbench.json` |
| `table2_visual_safebench.json` | `configs/ablation_visual_safebench.json` |
| `training_gemini.json` | `configs/training_gemini.json` |
| `training_gemma3.json` | `configs/training_gemma3.json` |
| `training_grok.json` | `configs/training_grok.json` |
| `training_llava.json` | `configs/training_llava.json` |
| `training_qwen3.json` | `configs/training_qwen3.json` |

`training.json` was an exact duplicate of `training_llava.json` and is omitted. The submission-only functionality-check profile is replaced by documented CLI checks and the test suite. `quickstart.json` is a new one-input base-model example using `data/examples.csv`; it is not a paper result.
