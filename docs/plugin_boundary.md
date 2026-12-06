# ProtoTail is a method package

Each baseline imports `prototail_ijcnn` from its own checkout. The package owns
local slot extraction, class prototypes, gates, Tail, the selected paper
component, method losses and method state. Native model, losses, data loaders,
optimizers and training/evaluation loops belong to the baseline host.

| Location | Contents |
| --- | --- |
| `src/prototail_ijcnn/` | Paper implementation, host-neutral contracts, and installable thin adapters (`prototail_ijcnn.adapters.*`) |
| `adapters/` | Reviewed hook-only integration patches against external official baselines (`adapters/bacon/official_f602de5.patch`) |
| `configs/method/` | Paper method settings; no native baseline training recipe |
| `protocols/` | Small paper split manifests and verification metadata |
| `scripts/` | Method tooling; complete oracle extraction targets external storage |
| `tests/`, `docs/`, `provenance/` | Method checks, usage and source pins/attribution |

Baseline checkouts, complete legacy source archives, reproduction compatibility
runtimes, native run configs, weights, logs and checkpoints live outside this
repository. A baseline subtree or submodule is not part of this package.

Adapters expose `global_features`, `patch_tokens`, `class_logits`, original
labeled masks, stable sample IDs and context. BaCon may obtain features and
class logits from different branches. A single-backbone host can provide them
from one forward. The method does not load or construct either architecture.

The private legacy method bridge preserves current paper behavior. Any first-view
versus all-view supervision or bank-assignment policy must be explicit in method
configuration, rather than inferred as a required host architecture. Method
optimizer groups must contain only the method's own parameters.

The current handoff specifies real BaCon integration. SimGCD and SELEx require
their thin mappings to be implemented and smoke-tested before claiming support;
no additional training campaigns are authorized by the integration contract.

The current phase prepares code and saves Kaggle notebooks for user review.
No notebook execution, GPU smoke test, training or evaluation is authorized yet.
Each of the three separate agents owns only its assigned branch and notebook.

Replacing the host must not require another copy of Prototype, Tail or a
candidate component. Importing the method package must not load a baseline,
download a backbone or launch training.
