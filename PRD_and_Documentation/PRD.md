# Product Requirements Document
# AI Model Debugger
**Working title:** AI Model Debugger  
**Document type:** Product Requirements Document (PRD)  
**Status:** Initial Product Specification  
**Product category:** AI Developer Tools / Mechanistic Interpretability / Model Observability

---

# 1. Executive Summary

## 1.1 Product Overview

AI Model Debugger is an interactive development and research environment designed to help developers, researchers, and AI engineers understand the internal computations of large language models.

Current LLM development tools primarily focus on observable behavior: inputs, outputs, API calls, latency, token usage, and evaluation results. However, these tools provide limited visibility into the internal computations responsible for generating a particular output.

AI Model Debugger aims to address this gap by providing a visual environment for inspecting, tracing, experimenting with, and validating the internal mechanisms of neural networks.

Users should be able to load a supported model, submit a prompt, inspect its internal activations, explore interpretable features, generate attribution graphs, and perform controlled interventions to determine how specific internal representations influence model behavior.

The product combines concepts from:

- VS Code: A structured development and inspection environment.
- Jupyter: An interactive experimentation environment.
- Gephi: A visual network and relationship exploration tool.
- Logic analyzers: A way to observe internal signals and computational activity.
- AI research assistants: Automated hypothesis generation and experiment execution.

The long-term objective is to make mechanistic interpretability accessible and practical for people who are not necessarily specialists in neural network research.

## 1.2 Product Vision

Create the primary development environment for understanding how neural networks work internally.

Users should eventually be able to ask questions such as:

- Why did this model produce this answer?
- What internal features contributed to this output?
- Is the model recalling information directly or performing intermediate computations?
- Which internal representations influence a particular behavior?
- What happens if a specific feature is suppressed or amplified?
- Does a model use different internal mechanisms to answer similar questions?
- Can an undesirable behavior be traced to a particular computational pathway?

The platform should help users move from observing model behavior to investigating and testing the mechanisms behind it.

## 1.3 Core Product Philosophy

The product should follow five principles:

1. **Visibility:** Make internal model activity understandable and accessible.
2. **Interactivity:** Allow users to explore individual features, connections, and computational pathways.
3. **Causal validation:** Support interventions against the original model rather than relying exclusively on reconstructed explanations.
4. **Automation:** Automate repetitive research and experimentation wherever possible.
5. **Scientific honesty:** Clearly distinguish observed activations, estimated contributions, validated causal effects, and uncertain interpretations.

A visualization must never imply more certainty than the underlying research supports.

---

# 2. Product Scope and Development Strategy

The product will be developed through three increasingly ambitious levels.

Each level is a distinct product milestone with its own functionality and deliverables.

## Level 1: Visualization Platform

**Objective:** Build a functional environment for loading supported models, inspecting their internal features, generating attribution graphs, and running manual interventions.

The primary focus is building the foundational software infrastructure and making existing interpretability research accessible through a usable interface.

The initial product should rely heavily on existing research, pretrained feature dictionaries, and open-source interpretability libraries.

**End result:** A working AI model debugger that allows users to investigate individual prompts and explore the internal computations associated with model outputs.

## Level 2: Automated Research Platform

**Objective:** Transform the visualization platform into an automated experimentation environment.

The platform should identify interesting internal behavior, generate potential explanations, propose experiments, perform interventions, and validate its hypotheses.

Users should no longer need to manually perform every step of an interpretability investigation.

**End result:** An AI-assisted research environment capable of automatically investigating model behavior and producing evidence-backed reports.

## Level 3: General-Purpose Interpretability Engine

**Objective:** Develop a scalable interpretability platform that works across different model architectures, sizes, and computational environments.

The system should increasingly automate feature discovery, interpretation, circuit tracing, causal investigation, and model comparison.

**End result:** A general-purpose environment for understanding and investigating the internal mechanisms of neural networks.

---

# 3. Target Users

## 3.1 Primary Users

### AI Researchers
Researchers studying neural network representations, model behavior, mechanistic interpretability, and internal computational mechanisms.

Primary needs:
- Explore internal features.
- Trace computational pathways.
- Generate attribution graphs.
- Perform interventions.
- Validate research hypotheses.
- Compare model behavior across experiments.

### AI Engineers and Developers
Engineers building, deploying, and debugging neural network applications.

Primary needs:
- Understand unexpected model outputs.
- Investigate hallucinations.
- Identify influential internal representations.
- Debug undesirable model behavior.
- Compare internal behavior between model versions.

### AI Safety Researchers
Researchers investigating model alignment, refusal mechanisms, harmful behavior, and potentially concerning internal representations.

Primary needs:
- Investigate refusal-related mechanisms.
- Identify features associated with undesirable outputs.
- Explore competing internal representations.
- Perform controlled causal experiments.
- Document evidence and limitations.

## 3.2 Secondary Users

- University students studying machine learning.
- Educators teaching neural networks.
- Independent AI researchers.
- AI evaluation teams.
- Organizations developing open-weight models.

## 3.3 User Experience Requirement

The platform should support two modes of interaction:

**Research Mode:** Exposes detailed technical information, numerical activations, model layers, feature identifiers, attribution values, and intervention settings.

**Exploration Mode:** Presents understandable visualizations, simplified descriptions, and guided workflows for users who do not have extensive interpretability experience.

Both modes must operate on the same underlying data and experiment infrastructure.

---

# 4. Core User Workflow

The primary product workflow should be consistent throughout development.

1. User selects or loads a supported model.
2. User selects an interpretability configuration or feature dictionary.
3. User enters a prompt.
4. The model generates an output.
5. The system captures internal activations.
6. The feature extraction system identifies active features.
7. The attribution engine calculates feature contributions and generates an attribution graph.
8. The user explores the graph and inspects individual features.
9. The user selects a feature or connection to investigate.
10. The user performs an intervention.
11. The original model is executed again with the modified activity.
12. The system compares the original and modified results.
13. The user saves the experiment and its findings.

The interface should make it possible to move between these steps without losing the context of the original experiment.

---

# 5. Level 1: Visualization Platform

## 5.1 Level 1 Objective

Build the foundational AI Model Debugger application.

The platform must allow users to inspect model internals and explore attribution graphs generated using existing interpretability infrastructure.

The primary objective is not to develop new interpretability algorithms. It is to integrate existing algorithms into a cohesive, usable product.

## Phase 1.1: Model Integration and Execution Infrastructure

### Objective

Establish a reliable environment for loading supported open-weight models and accessing their internal computations.

### Functional Requirements

**Model Management**
- Support loading locally hosted open-weight models.
- Provide a model selection interface.
- Display model name, architecture, parameter count, and configuration.
- Display available interpretability assets for each model.
- Allow users to select an available feature dictionary or transcoder.
- Detect unsupported model architectures or incompatible interpretability assets.
- Maintain a registry of supported models.

**Model Execution**
- Allow users to submit text prompts.
- Generate model outputs.
- Capture token-level model activity.
- Support configurable generation parameters.
- Store prompt, output, model configuration, and experiment metadata.
- Support deterministic execution where possible through fixed random seeds and controlled sampling settings.

**Activation Extraction**
- Capture activations from supported transformer components.
- Support extraction from multiple model layers.
- Capture residual stream and relevant intermediate computations.
- Store activations in a format suitable for downstream interpretability operations.
- Support token-level activation inspection.

### Initial Technical Requirements

- Python
- PyTorch
- Hugging Face Transformers
- GPU execution environment
- FastAPI
- Docker

The initial architecture should separate model execution from the frontend.

GPU-intensive operations must run in dedicated backend workers.

### Deliverables

- Functional model loader.
- Model registry.
- Prompt execution interface.
- Activation extraction pipeline.
- Backend API.
- Basic experiment storage.

### Phase 1.1 Acceptance Criteria

- A user can load a supported model.
- A user can submit a prompt and receive a model response.
- The system can capture internal activations.
- Activation data can be retrieved and inspected.
- Model and experiment metadata are saved.
- Unsupported configurations produce understandable errors.

### Decision Gate 1.1: Model and Execution Architecture

Before proceeding, make the following decisions:

1. Which model architecture will serve as the initial reference implementation?
2. Should the initial target be Gemma 2 2B, or should model selection be driven by the availability and maturity of pretrained interpretability assets?
3. Which transformer components must be captured in the first release?
4. Will the application initially support one GPU worker or a distributed execution environment?
5. Should users be able to bring their own local model, or should the initial release support only predefined models?

**Required outcome:** A documented reference model, supported execution configuration, and agreed-upon activation extraction interface.

Do not expand model support until the reference implementation is reliable.

---

## Phase 1.2: Feature Extraction and Feature Explorer

### Objective

Integrate sparse feature extraction and provide an interface for inspecting individual internal representations.

### Functional Requirements

**Feature Extraction**
- Integrate an existing Sparse Autoencoder (SAE), transcoder, or cross-layer transcoder implementation.
- Load compatible pretrained feature dictionaries.
- Convert captured model activations into feature activations.
- Identify active features at each relevant token position.
- Display activation strengths.
- Support feature extraction across multiple layers.
- Preserve the relationship between original activations and extracted features.

**Feature Explorer**

Users must be able to:
- View active features associated with a prompt.
- Search for features by identifier or description.
- Sort features by activation strength.
- Filter by model layer.
- Inspect feature activation patterns across tokens.
- View example text that activates a feature.
- Inspect feature descriptions and metadata.
- Navigate from a feature to its related connections.

**Feature Details Panel**

Selecting an individual feature should display:

- Feature identifier.
- Layer or computational location.
- Activation strength.
- Associated token positions.
- Feature description, when available.
- Example activating contexts.
- Relevant upstream and downstream features.
- Available intervention controls.

### Deliverables

- Feature extraction integration.
- Feature dictionary management.
- Feature browser.
- Feature details panel.
- Token-level activation visualization.

### Acceptance Criteria

- The system can extract features from captured activations using a compatible pretrained dictionary.
- Active features are displayed with their numerical activation values.
- Users can inspect individual features.
- Feature details remain synchronized with the selected prompt and model.
- Feature metadata is traceable to its source.

### Decision Gate 1.2: Feature Representation Strategy

This is a major architectural decision.

Determine:

1. Whether to use SAEs, transcoders, cross-layer transcoders, or multiple approaches.
2. Whether the system should abstract different feature extraction methods behind a common interface.
3. How feature identifiers and metadata will be stored.
4. How to handle overlapping, polysemantic, or poorly understood features.
5. Whether feature descriptions should be imported from existing research or generated by the application.

**Required outcome:** A standardized feature representation schema that can support future extraction methods without requiring a complete frontend redesign.

The platform must not assume that every feature corresponds to one clean human-understandable concept.

---

## Phase 1.3: Attribution Engine and Graph Generation

### Objective

Generate interactive graphs showing relationships between internal features and model outputs.

### Functional Requirements

**Attribution Calculation**
- Integrate an existing attribution graph implementation.
- Calculate contributions between relevant features.
- Identify influential upstream and downstream features.
- Support attribution tracing from a selected output token.
- Rank connections by estimated contribution.
- Preserve attribution values and computational metadata.

**Graph Generation**

The system should automatically generate a directed graph containing:

- Feature nodes.
- Input and output token nodes where appropriate.
- Directed connections.
- Attribution values.
- Layer information.
- Computational relationships.
- Relevant model output information.

**Graph Interaction**

Users must be able to:

- Zoom and pan.
- Select individual nodes.
- Select individual connections.
- Expand upstream connections.
- Expand downstream connections.
- Hide irrelevant nodes.
- Filter by layer.
- Filter by attribution strength.
- Highlight paths between selected nodes.
- Isolate a feature and its surrounding circuit.
- Reorganize the graph.
- Reset the graph to its original state.

**Node Details**

Selecting a node should open a details panel showing its feature information, activation strength, attribution relationships, and available interventions.

**Graph Performance**

- Support graphs with large numbers of nodes and connections.
- Implement graph pruning and relevance filtering.
- Avoid rendering every possible connection by default.
- Preserve access to hidden connections through expansion.

### Deliverables

- Attribution calculation integration.
- Graph generation pipeline.
- Interactive graph interface.
- Node and connection inspection.
- Graph filtering and expansion.

### Acceptance Criteria

- A user can generate an attribution graph for a supported prompt.
- Graph nodes correspond to actual extracted features or explicitly identified model components.
- Connections display their associated attribution values.
- Selecting a node displays relevant feature information.
- Users can explore upstream and downstream relationships.
- Graph data can be exported and saved.

### Decision Gate 1.3: Attribution and Graph Semantics

Determine:

1. Which attribution algorithm will be used initially?
2. Which connections are represented as edges?
3. How will attribution values be normalized and displayed?
4. How will positive and negative contributions be represented?
5. How will graph pruning work?
6. How will the system distinguish direct contributions from reconstructed or estimated relationships?
7. Should graphs be generated around the entire output or individual output tokens?

**Required outcome:** A documented graph data schema, attribution methodology, and visualization standard.

The interface must clearly distinguish an attribution estimate from a validated causal relationship.

---

## Phase 1.4: Intervention Laboratory

### Objective

Allow users to modify internal feature activity and observe how those changes affect the original model.

This is one of the most important components of the entire product.

### Functional Requirements

**Intervention Controls**

Users must be able to:
- Suppress a selected feature.
- Amplify a selected feature.
- Set a feature to a specified activation value.
- Replace or patch one feature activation with another.
- Intervene at selected token positions.
- Intervene at selected computational locations.
- Compare multiple interventions.

**Experiment Execution**

The system must:
- Preserve the original model execution as a baseline.
- Apply the requested intervention to the original model.
- Execute the modified model.
- Capture the modified activations.
- Record the modified output.
- Calculate differences between the baseline and intervention.
- Preserve all intervention parameters.

**Comparison Interface**

Display:

- Original model output.
- Modified model output.
- Token probability differences.
- Changes in relevant feature activations.
- Changes in attribution relationships where available.
- Intervention parameters.

Users should be able to compare original and modified behavior side by side.

**Experiment Safety**

- Interventions must operate on isolated execution instances or controlled model state.
- The original model weights must not be modified.
- Every intervention must be reversible.
- Experiments must preserve the original baseline.
- Failed interventions must not corrupt future experiments.

### Deliverables

- Intervention execution engine.
- Feature manipulation controls.
- Original-versus-modified comparison interface.
- Intervention history.
- Experiment metadata storage.

### Acceptance Criteria

- A user can select a feature and suppress or amplify it.
- The intervention is applied to the original model, not merely to a visualization.
- The system produces a new model execution.
- The resulting output can be compared with the original.
- Intervention parameters and results are saved.
- The user can reproduce an experiment.

### Decision Gate 1.4: Intervention Semantics and Scientific Validity

Determine:

1. How will feature activations be modified?
2. Which intervention operations are supported?
3. How will feature interventions map back into the original model's computational space?
4. How will token positions and intervention locations be selected?
5. How will the application handle out-of-distribution activation values?
6. How will intervention results be distinguished from natural model behavior?
7. What constitutes sufficient evidence that an intervention had a causal effect?

**Required outcome:** A validated intervention methodology and a documented experiment execution contract.

A change in model output must not automatically be presented as proof that the feature has a simple or exclusive causal role.

---

## Phase 1.5: Core Application and User Experience

### Objective

Integrate all previous components into a cohesive application.

### Primary Interface Layout

The application should contain five major areas:

**1. Prompt and Output Panel**
- Model selection.
- Prompt editor.
- Generation controls.
- Original model response.
- Token-level inspection.

**2. Feature Explorer**
- Active features.
- Feature search.
- Layer filtering.
- Activation strengths.
- Feature metadata.

**3. Attribution Graph**
- Interactive directed graph.
- Feature nodes.
- Connection weights.
- Path exploration.
- Graph filtering.

**4. Intervention Laboratory**
- Feature modification controls.
- Intervention execution.
- Experiment comparison.
- Intervention history.

**5. Experiment Workspace**
- Saved experiments.
- Experiment metadata.
- Previous results.
- Graph snapshots.
- Reproducibility information.

### Additional Requirements

- Responsive desktop-first interface.
- Persistent experiment context.
- Clear loading and execution states.
- Useful error messages.
- Tooltips for technical terminology.
- Research Mode and Exploration Mode.
- Exportable graph data.
- Exportable experiment reports.

### Suggested Technology

Frontend:
- React
- TypeScript
- Cytoscape.js

Backend:
- Python
- FastAPI
- PyTorch

Interpretability:
- Circuit Tracer where compatible
- TransformerLens where appropriate
- Neuronpedia-compatible feature data

Storage:
- PostgreSQL
- Parquet for large activation datasets

Infrastructure:
- Docker
- Separate GPU execution workers
- Redis and Celery for background jobs

These are proposed technologies, not mandatory dependencies. The final stack should be confirmed at the relevant decision gates.

### Deliverables

- Complete application interface.
- Integrated backend services.
- Graph visualization environment.
- Experiment workspace.
- User documentation.

### Acceptance Criteria

A user must be able to complete the following workflow without manually manipulating backend code:

1. Load a supported model.
2. Submit a prompt.
3. Inspect its internal features.
4. Generate an attribution graph.
5. Select and investigate a feature.
6. Perform an intervention.
7. Compare the results.
8. Save the experiment.

### Decision Gate 1.5: Product Architecture and UX

Determine:

1. Whether the product is a standalone desktop application or browser-based application.
2. Whether model execution is local, remote, or both.
3. How model and experiment state will persist.
4. Whether users need accounts and project workspaces.
5. How Research Mode and Exploration Mode will differ.
6. Which operations should be synchronous versus background jobs.

**Required outcome:** A complete architecture and user experience specification.

---

## Phase 1.6: Level 1 Validation and Release

### Objective

Validate the product against known interpretability examples and establish a stable baseline for future development.

### Functional Validation

Test:
- Model loading.
- Activation extraction.
- Feature extraction.
- Attribution graph generation.
- Graph navigation.
- Intervention execution.
- Output comparison.
- Experiment persistence.

### Scientific Validation

Use known examples from published interpretability research.

The Dallas, Texas, Austin example should be an initial reference experiment if compatible model assets are available.

Validation should establish:
- Whether expected features activate.
- Whether relevant connections appear.
- Whether the graph is consistent with the documented experiment.
- Whether interventions produce the expected changes.
- Whether limitations are clearly communicated.

### Deliverables

- Stable Level 1 release.
- Reference experiments.
- Technical documentation.
- Known limitations document.
- Initial performance benchmarks.

### Decision Gate 1.6: Level 1 Product Readiness

Before beginning Level 2, determine:

1. Is the platform reliable enough for repeated experiments?
2. Are graph outputs scientifically useful?
3. Can users independently understand and operate the interface?
4. Are interventions reproducible?
5. Are the core interfaces sufficiently stable for automation?
6. Which limitations must be addressed before automated research is introduced?

**Level 1 Exit Criteria:**

The application can reliably support manual investigations of model internals using supported models and pretrained interpretability assets.

---

# 6. Level 2: Automated Research Platform

## 6.1 Level 2 Objective

Transform AI Model Debugger from a manual inspection environment into an automated interpretability research assistant.

The system should assist users in discovering interesting features, identifying possible computational pathways, developing hypotheses, and testing those hypotheses through controlled experiments.

The goal is to reduce the amount of manual research required to investigate a model's behavior.

## Phase 2.1: Automated Feature Interpretation

### Objective

Automatically generate human-readable descriptions of internal features.

### Functional Requirements

**Feature Context Collection**

For each feature, the system should collect:
- Strongly activating examples.
- Weakly activating examples.
- Suppressing examples where applicable.
- Associated tokens.
- Layer information.
- Activation distributions.
- Related features.

**Automated Description Generation**

Use an LLM to generate:
- A short feature label.
- A detailed feature description.
- Example contexts.
- Potential semantic interpretations.
- Confidence or uncertainty indicators.

**Feature Validation**

The system should test generated descriptions against additional examples.

It should identify:
- Examples consistent with the description.
- Examples inconsistent with the description.
- Potentially polysemantic behavior.
- Features that cannot be reliably interpreted.

**Feature Search**

Allow users to search features using natural language.

For example:

"Find features associated with geographic locations."

The system should return relevant candidate features with supporting evidence.

### Deliverables

- Automated feature labeling pipeline.
- Feature interpretation model integration.
- Feature description database.
- Semantic feature search.
- Description validation interface.

### Acceptance Criteria

- The system can generate descriptions for previously unlabeled features.
- Descriptions include supporting examples.
- Users can inspect evidence behind each description.
- The system can flag ambiguous or inconsistent features.
- Generated labels are not automatically treated as ground truth.

### Decision Gate 2.1: Feature Interpretation Strategy

Determine:

1. Which LLM will generate feature descriptions?
2. Will descriptions use a single feature's examples or relationships with surrounding features?
3. How will confidence be calculated?
4. How will feature descriptions be versioned?
5. Will users be able to correct labels?
6. How will contradictory interpretations be handled?

**Required outcome:** A standardized feature interpretation process with evidence tracking and human review capabilities.

---

## Phase 2.2: Automated Circuit Discovery

### Objective

Automatically identify potentially meaningful computational pathways within attribution graphs.

### Functional Requirements

The system should:
- Identify high-attribution pathways.
- Detect clusters of related features.
- Identify features with unusually high influence.
- Find repeated computational patterns.
- Detect potential shortcuts and direct associations.
- Identify alternative pathways contributing to the same output.
- Highlight features with significant positive or negative contributions.
- Generate simplified circuit summaries.

**Circuit Exploration**

Users should be able to request:

"Find the most influential pathways contributing to this output."

The system should return:
- Candidate pathways.
- Important features.
- Attribution values.
- Supporting graph evidence.
- Alternative pathways.
- Potential uncertainties.

**Circuit Comparison**

The system should compare:
- Different prompts.
- Different output tokens.
- Different model layers.
- Different model versions.
- Different feature extraction configurations.

### Deliverables

- Automated graph analysis engine.
- Circuit discovery algorithms.
- Circuit clustering.
- Circuit ranking.
- Circuit comparison interface.

### Acceptance Criteria

- The system identifies candidate pathways without manual node selection.
- Candidate circuits can be ranked and filtered.
- Users can inspect the original graph behind every identified circuit.
- Alternative pathways are preserved rather than hidden.
- Results are reproducible.

### Decision Gate 2.2: Circuit Definition and Discovery

Determine:

1. What qualifies as a circuit?
2. Should circuits be defined by attribution thresholds, graph topology, functional behavior, or a combination?
3. How should the system handle multiple pathways contributing to one output?
4. How should graph simplification work?
5. Which circuit discovery methods are computationally practical?
6. How will circuit importance be measured?

**Required outcome:** A documented definition of a circuit and a repeatable circuit discovery methodology.

---

## Phase 2.3: Automated Experiment Generation

### Objective

Allow the system to propose experiments based on observations from attribution graphs and feature relationships.

### Functional Requirements

The system should generate hypotheses such as:

- Feature A appears to contribute to Feature B.
- Feature B may be necessary for the model to produce Output C.
- Feature A may represent a direct association rather than an intermediate computation.
- Two prompts may use different internal pathways to produce the same answer.
- A specific feature may contribute to an unexpected model behavior.

**Experiment Planning**

For each hypothesis, the system should propose:
- The hypothesis being tested.
- Relevant features.
- The intended intervention.
- Expected results.
- Alternative possible results.
- The reasoning behind the experiment.

**Experiment Types**

- Feature ablation.
- Feature amplification.
- Feature replacement.
- Activation patching.
- Prompt comparison.
- Token position comparison.
- Feature necessity testing.
- Feature sufficiency testing, where methodologically appropriate.

### Deliverables

- Hypothesis generation engine.
- Experiment planning system.
- Experiment configuration interface.
- Experiment queue.

### Acceptance Criteria

- The system can propose experiments from an existing attribution graph.
- Every experiment has an explicit hypothesis.
- Expected outcomes are documented before execution.
- Users can review and approve experiments.
- Experiments can be executed individually.

### Decision Gate 2.3: AI Research Assistant Autonomy

Determine:

1. Should the AI only recommend experiments or execute them automatically?
2. Which experiments require explicit user approval?
3. How will experiment complexity be limited?
4. How will the system prevent invalid or redundant experiments?
5. Should experiment generation be based on predefined templates or LLM-generated plans?
6. How will the system distinguish an interesting hypothesis from a well-supported hypothesis?

**Required outcome:** A defined autonomy model, approval process, and experiment specification format.

The initial implementation should require user approval before executing experiments that modify model activity.

---

## Phase 2.4: Automated Causal Validation

### Objective

Evaluate whether the relationships identified in attribution graphs correspond to meaningful causal effects in the original model.

### Functional Requirements

The system should:
- Automatically execute proposed interventions.
- Compare intervention results with baseline behavior.
- Measure changes in token probabilities.
- Measure changes in feature activations.
- Test whether proposed pathways are necessary for a behavior.
- Test whether selected features can reproduce aspects of a behavior.
- Identify interventions that produce unexpected results.
- Flag inconsistencies between attribution predictions and observed model behavior.

**Validation Categories**

Results should be classified into categories such as:

- Supported by intervention.
- Partially supported.
- Not supported.
- Inconclusive.
- Invalid experiment.

These classifications must be based on documented criteria.

**Validation Reports**

Each report should contain:
- Original hypothesis.
- Original graph.
- Intervention details.
- Expected result.
- Observed result.
- Quantitative comparison.
- Limitations.
- Conclusion.

### Deliverables

- Automated intervention execution.
- Validation scoring system.
- Experiment comparison engine.
- Causal validation reports.

### Acceptance Criteria

- The system can execute experiments generated in Phase 2.3.
- Observed outcomes are compared against predicted outcomes.
- Results are recorded against the original hypothesis.
- Unsupported hypotheses are explicitly identified.
- Validation evidence can be inspected by the user.

### Decision Gate 2.4: Causal Evidence Standards

Determine:

1. What evidence is sufficient to classify a hypothesis as supported?
2. Which metrics should be used?
3. How should interactions between features be tested?
4. How will confounding effects be identified?
5. How will intervention artifacts be detected?
6. When should the system report inconclusive results?
7. Should multiple independent interventions be required before assigning confidence?

**Required outcome:** A documented causal validation framework.

This is a critical scientific decision. Automated confidence scores must not imply stronger evidence than the experiments actually provide.

---

## Phase 2.5: Automated Research Agent

### Objective

Create an AI research assistant that coordinates the interpretability workflow.

### Functional Requirements

Users should be able to submit requests such as:

"Investigate why the model associates Dallas with Austin."

The research agent should:

1. Identify the relevant model and prompt.
2. Retrieve available interpretability assets.
3. Execute the prompt.
4. Inspect active features.
5. Generate an attribution graph.
6. Identify relevant pathways.
7. Form hypotheses.
8. Generate proposed experiments.
9. Execute approved experiments.
10. Evaluate the results.
11. Produce a final report.

**Agent Capabilities**

- Natural language task interpretation.
- Tool selection.
- Experiment planning.
- Graph analysis.
- Feature interpretation.
- Controlled experiment execution.
- Result evaluation.
- Report generation.

**Agent Restrictions**

- Must not fabricate features, activations, or attribution values.
- Must not report an experiment as completed unless it was executed.
- Must distinguish generated interpretations from measured results.
- Must preserve experiment provenance.
- Must not silently modify baseline configurations.
- Must expose uncertainty and incomplete investigations.

### Deliverables

- Research agent.
- Tool orchestration layer.
- Agent execution history.
- Research task interface.
- Automated research reports.

### Acceptance Criteria

- A user can initiate an investigation using natural language.
- The agent can complete the supported research workflow.
- Every reported result is linked to actual experiment data.
- The user can inspect each step.
- The agent can identify when it lacks sufficient information.

### Decision Gate 2.5: Agent Architecture

Determine:

1. Should the agent use a single orchestrator or specialized agents?
2. Which tools can it invoke?
3. How should execution state be maintained?
4. How will failed experiments be retried?
5. What operations require approval?
6. How will the agent avoid circular or redundant investigations?
7. Should the agent support parallel experiment execution?

**Required outcome:** A defined agent architecture with explicit tool permissions, execution boundaries, and reproducibility requirements.

---

## Phase 2.6: Research Workspace and Reporting

### Objective

Turn completed investigations into reusable research artifacts.

### Functional Requirements

Users should be able to:
- Save research projects.
- Organize experiments.
- Compare investigation results.
- Annotate features and circuits.
- Add notes to graphs.
- Share experiment configurations.
- Export reports.
- Reproduce previous experiments.

**Report Contents**

- Research question.
- Model and configuration.
- Prompt and output.
- Feature interpretations.
- Attribution graph.
- Identified pathways.
- Hypotheses.
- Interventions.
- Experimental results.
- Confidence and limitations.
- Final findings.

### Deliverables

- Research project management.
- Experiment history.
- Report generation.
- Export functionality.
- Reproducibility tools.

### Decision Gate 2.6: Research Data and Collaboration

Determine:

1. Whether projects are private or shareable.
2. Whether multi-user collaboration is required.
3. How experiment data is versioned.
4. How long activation data is retained.
5. How reports reference the underlying data.
6. Whether experiments can be exported and reproduced on another installation.

**Required outcome:** A durable research data model and project management strategy.

---

## Phase 2.7: Level 2 Validation and Release

### Objective

Validate that automated research provides meaningful improvements over manual investigation.

### Validation Scenarios

The system should be tested against:
- Known interpretability examples.
- Simple factual associations.
- Multi-step factual relationships.
- Mathematical reasoning examples.
- Known refusal-related mechanisms.
- Unexpected or incorrect model behavior.

### Evaluation Criteria

- Quality of generated feature descriptions.
- Relevance of discovered circuits.
- Accuracy of experiment predictions.
- Reproducibility of interventions.
- Quality of research reports.
- Reduction in manual investigation steps.
- Ability to identify inconclusive findings.

### Decision Gate 2.7: Automation Readiness

Determine:

1. Are automated investigations producing useful results?
2. Do generated hypotheses have sufficient supporting evidence?
3. Are intervention experiments reproducible?
4. Is the agent reliably distinguishing evidence from speculation?
5. Is the automation meaningfully reducing research effort?
6. Which processes remain too model-specific for generalization?

**Level 2 Exit Criteria:**

The platform can autonomously assist with end-to-end investigations of supported model behavior, while keeping users informed and in control of consequential experimental decisions.

---

# 7. Level 3: General-Purpose Interpretability Engine

## 7.1 Level 3 Objective

Develop a more general system capable of interpreting different model architectures, discovering internal features, comparing model mechanisms, and automating increasingly complex research.

Level 3 moves beyond integrating existing interpretability assets and begins developing the underlying infrastructure and research capabilities needed to support broader model coverage.

## Phase 3.1: Multi-Architecture Model Support

### Objective

Remove the dependency on a single model architecture.

### Functional Requirements

Support multiple model families and architectures.

The platform should:
- Provide a standardized model adapter interface.
- Identify architecture-specific computational components.
- Support architecture-specific activation extraction.
- Support different attention implementations.
- Support different model execution backends.
- Manage architecture-specific feature extraction assets.
- Detect unsupported components.
- Provide consistent frontend behavior across supported models.

**Potential Model Families**

- Gemma.
- Llama.
- Qwen.
- Other compatible open-weight transformer architectures.

Support should be added based on technical feasibility and interpretability asset availability.

### Deliverables

- Model adapter framework.
- Architecture registry.
- Standardized activation interface.
- Expanded model support.
- Compatibility testing framework.

### Decision Gate 3.1: Universal Model Interface

Determine:

1. Which internal components can be standardized?
2. Which components require architecture-specific implementations?
3. How will non-transformer architectures be supported?
4. Should the platform support multimodal models?
5. Which model execution backends will be supported?
6. How will architecture-specific interpretability methods be integrated?

**Required outcome:** A stable abstraction layer that accommodates architectural differences without forcing all models into an inaccurate common representation.

---

## Phase 3.2: Automated Feature Discovery

### Objective

Reduce dependence on externally provided feature dictionaries and develop capabilities for discovering interpretable representations.

### Functional Requirements

The system should support:
- Training or fine-tuning sparse autoencoders.
- Training or integrating transcoders.
- Feature extraction across selected model layers.
- Feature dictionary evaluation.
- Dead feature detection.
- Feature splitting and merging analysis.
- Feature activation distribution analysis.
- Feature quality benchmarking.

**Feature Quality Assessment**

Evaluate:
- Reconstruction quality.
- Sparsity.
- Feature activation frequency.
- Interpretability.
- Stability.
- Feature completeness.
- Polysemanticity.
- Consistency across contexts.

**Feature Dictionary Management**

- Store feature dictionaries.
- Track training configurations.
- Version dictionaries.
- Compare dictionary quality.
- Associate dictionaries with model versions.
- Maintain compatibility metadata.

### Deliverables

- Feature training pipeline.
- Automated feature discovery tools.
- Feature dictionary evaluation framework.
- Feature registry.
- Dictionary version management.

### Decision Gate 3.2: Feature Discovery Strategy

Determine:

1. Which feature extraction algorithms should be developed internally?
2. Which should remain external integrations?
3. How should feature quality be measured?
4. What computational resources are required?
5. Should dictionaries be trained for entire models or selected layers?
6. How will the platform handle feature splitting and superposition?
7. How will dictionary quality be benchmarked across models?

**Required outcome:** A validated feature discovery and quality assessment strategy.

---

## Phase 3.3: Advanced Circuit Discovery

### Objective

Develop more advanced methods for identifying computational circuits and understanding their functions.

### Functional Requirements

The platform should investigate:
- Multi-layer circuits.
- Interacting features.
- Parallel computational pathways.
- Attention-mediated relationships.
- Residual stream contributions.
- Nonlinear interactions.
- Feature competition.
- Alternative computational routes.
- Circuits associated with specific behaviors.

**Advanced Graph Capabilities**

- Hierarchical graph representations.
- Circuit clustering.
- Cross-layer graph exploration.
- Circuit comparison across models.
- Circuit decomposition.
- Graph-level annotations.
- Automated circuit summaries.

**Functional Circuit Testing**

The system should evaluate whether identified circuits are associated with specific model behaviors.

It should support controlled experiments involving multiple features and interactions.

### Deliverables

- Advanced circuit discovery algorithms.
- Multi-layer graph support.
- Hierarchical visualization.
- Circuit comparison engine.
- Functional circuit evaluation.

### Decision Gate 3.3: Circuit Completeness and Representation

Determine:

1. How should the platform define a complete circuit?
2. How should it represent nonlinear interactions?
3. How should it handle parallel pathways?
4. Can multiple attribution methods be combined?
5. How should circuits be compared across different models?
6. What constitutes a sufficiently validated circuit?

**Required outcome:** A consistent framework for representing and evaluating complex computational circuits.

---

## Phase 3.4: Cross-Model Mechanistic Comparison

### Objective

Allow users to compare internal mechanisms between different models.

### Functional Requirements

Users should be able to:
- Run the same prompt across multiple models.
- Compare model outputs.
- Compare feature activation patterns.
- Compare candidate circuits.
- Identify shared representations.
- Identify different computational pathways.
- Compare refusal mechanisms.
- Investigate differences in factual recall.
- Compare behavior across model versions.

**Comparison Examples**

- Does Gemma use the same internal mechanism as Llama to answer a factual question?
- Do two models use similar representations for geographic relationships?
- Does a newer model use a different pathway to generate the same output?
- Are refusal-related features structurally similar between models?

### Deliverables

- Multi-model experiment runner.
- Cross-model feature comparison.
- Circuit comparison interface.
- Comparative reports.

### Decision Gate 3.4: Cross-Model Representation Alignment

Determine:

1. How will features from different models be aligned?
2. Can feature similarity be measured meaningfully?
3. Should alignment be based on activation behavior, functional effects, or both?
4. How will differences in architecture be handled?
5. How should incomparable features be represented?
6. What evidence is required before describing two features as equivalent?

**Required outcome:** A defensible cross-model comparison methodology.

---

## Phase 3.5: Continuous Model Monitoring and Behavior Investigation

### Objective

Extend interpretability beyond individual research sessions into ongoing model evaluation and monitoring.

### Functional Requirements

The platform should:
- Monitor selected model behaviors.
- Identify unusual activation patterns.
- Detect changes in feature distributions.
- Compare behavior between model versions.
- Flag unexpected internal activity.
- Associate internal changes with evaluation failures.
- Generate investigation tasks.
- Preserve monitoring history.

**Potential Use Cases**

- Detecting unexpected changes after fine-tuning.
- Investigating regressions between model versions.
- Identifying changes in refusal-related mechanisms.
- Investigating new hallucination patterns.
- Monitoring selected internal features in controlled deployments.

Monitoring must be performed only on model executions for which the required internal access is available.

### Deliverables

- Monitoring pipeline.
- Feature activity baselines.
- Anomaly detection.
- Model version comparison.
- Automated investigation triggers.

### Decision Gate 3.5: Monitoring Architecture

Determine:

1. Should monitoring happen in real time or through batch analysis?
2. Which activations should be captured continuously?
3. How will monitoring affect inference performance?
4. How should anomaly thresholds be established?
5. How will false positives be handled?
6. How will monitoring data be stored and secured?

**Required outcome:** A monitoring architecture that balances computational cost, scientific usefulness, and performance.

---

## Phase 3.6: Advanced Research Agent

### Objective

Develop an increasingly autonomous research system capable of conducting complex investigations.

### Functional Requirements

The agent should be able to:

- Identify an observed model behavior.
- Generate multiple competing hypotheses.
- Determine which evidence is missing.
- Design experiments to distinguish between hypotheses.
- Execute controlled experiments.
- Analyze conflicting results.
- Explore alternative computational pathways.
- Identify limitations in its own investigation.
- Recommend additional experiments.
- Produce comprehensive research reports.

**Advanced Capabilities**

- Multi-stage research planning.
- Parallel experiment execution.
- Cross-model investigations.
- Automated literature and experiment reference management.
- Adaptive experiment selection.
- Research memory.
- Experiment prioritization.
- Automated reproducibility checks.

### Deliverables

- Advanced research agent.
- Multi-hypothesis investigation engine.
- Adaptive experiment planner.
- Cross-model research workflows.
- Research knowledge base.

### Decision Gate 3.6: Autonomous Research Boundaries

Determine:

1. Which investigations can run without user approval?
2. Which experiments require human review?
3. How will the agent decide when it has sufficient evidence?
4. How will it avoid reinforcing its own incorrect hypotheses?
5. How will conflicting experimental results be resolved?
6. How will research conclusions be independently verified?

**Required outcome:** An autonomy framework that allows complex investigations while preserving scientific reliability and user control.

---

## Phase 3.7: Level 3 Validation and Release

### Objective

Establish the platform as a general-purpose interpretability environment.

### Validation Requirements

Test across:
- Multiple model architectures.
- Multiple model sizes.
- Different feature extraction approaches.
- Different attribution methods.
- Different computational environments.
- Different types of model behavior.

### Validation Criteria

- Model compatibility.
- Feature discovery quality.
- Circuit discovery quality.
- Intervention reproducibility.
- Cross-model comparison reliability.
- Automated investigation quality.
- Computational efficiency.
- Scientific transparency.

### Decision Gate 3.7: General-Purpose Readiness

Determine:

1. Is the system genuinely architecture-independent where claimed?
2. Can it discover features without relying entirely on external dictionaries?
3. Are discovered circuits supported by causal experiments?
4. Are cross-model comparisons scientifically defensible?
5. Can automated research operate reliably at scale?
6. Are the results useful to researchers beyond the development team?

**Level 3 Exit Criteria:**

The platform supports a broad range of models and interpretability approaches, with automated feature discovery, circuit investigation, causal testing, and research workflows.

---

# 8. System Architecture

## 8.1 Proposed High-Level Architecture

The system should use a modular architecture that separates model execution, interpretability calculations, graph generation, and visualization.

### Frontend

Responsibilities:
- User interface.
- Prompt submission.
- Feature exploration.
- Graph visualization.
- Intervention configuration.
- Experiment comparison.
- Research workspace.

Proposed technologies:
- React.
- TypeScript.
- Cytoscape.js.

### API and Application Backend

Responsibilities:
- User and project management.
- Experiment orchestration.
- Model selection.
- Job management.
- Data retrieval.
- Authentication and authorization.
- Frontend communication.

Proposed technology:
- Python.
- FastAPI.

### Model Execution Service

Responsibilities:
- Load models.
- Execute prompts.
- Capture activations.
- Execute modified forward passes.
- Manage GPU resources.
- Handle model state isolation.

Proposed technologies:
- PyTorch.
- Hugging Face Transformers.
- CUDA-compatible GPU infrastructure.

### Interpretability Service

Responsibilities:
- Feature extraction.
- Feature dictionary management.
- Attribution calculation.
- Circuit discovery.
- Intervention mapping.
- Causal validation.

Proposed integrations:
- Circuit Tracer.
- TransformerLens.
- Sparse Autoencoder implementations.
- Transcoder implementations.

### Research Agent Service

Introduced in Level 2.

Responsibilities:
- Hypothesis generation.
- Experiment planning.
- Tool orchestration.
- Automated execution.
- Result interpretation.
- Report generation.

### Data Layer

Responsibilities:
- Model metadata.
- Feature dictionaries.
- Experiment configurations.
- Activation storage.
- Attribution graphs.
- Intervention results.
- Research reports.

Proposed technologies:
- PostgreSQL for structured data.
- Parquet for large numerical datasets.
- Object storage for larger experiment artifacts.

### Background Processing

Responsibilities:
- Model loading.
- GPU execution.
- Attribution generation.
- Feature extraction.
- Experiment execution.
- Automated research tasks.

Proposed technology:
- Redis and Celery, subject to performance validation.

## 8.2 Architectural Principle

The frontend must never be tightly coupled to a specific model architecture or interpretability algorithm.

All model execution and interpretability methods should communicate through standardized backend interfaces.

This will allow new models and research methods to be integrated without rebuilding the application.

---

# 9. Core Data Structures

The application should establish standardized data structures early in development.

## 9.1 Model

Stores:
- Model ID.
- Model name.
- Architecture.
- Parameter count.
- Model version.
- Weight source.
- Execution configuration.
- Supported operations.
- Compatibility information.

## 9.2 Feature

Stores:
- Feature ID.
- Model ID.
- Feature dictionary ID.
- Layer or computational location.
- Activation information.
- Feature description.
- Description source.
- Example contexts.
- Interpretation confidence.
- Feature metadata.

## 9.3 Attribution Graph

Stores:
- Graph ID.
- Experiment ID.
- Model ID.
- Source token.
- Target output token.
- Nodes.
- Edges.
- Attribution values.
- Graph generation method.
- Pruning configuration.
- Generation metadata.

## 9.4 Intervention

Stores:
- Intervention ID.
- Target feature.
- Original activation.
- Modified activation.
- Intervention type.
- Token position.
- Computational location.
- Execution configuration.
- Resulting model output.

## 9.5 Experiment

Stores:
- Experiment ID.
- Research project ID.
- Model ID.
- Prompt.
- Original output.
- Graph reference.
- Intervention references.
- Hypothesis.
- Expected result.
- Observed result.
- Validation status.
- Execution configuration.
- Timestamp.

## 9.6 Research Report

Stores:
- Report ID.
- Research question.
- Model configuration.
- Experiment references.
- Graph references.
- Hypotheses.
- Findings.
- Supporting evidence.
- Limitations.
- Conclusions.

All stored artifacts should preserve their relationships so that a research conclusion can be traced back to the exact experiment and model configuration that produced it.

---

# 10. Non-Functional Requirements

## 10.1 Performance

- The frontend should remain responsive during GPU-intensive operations.
- Long-running operations should execute asynchronously.
- Users should receive execution status updates.
- Graph rendering should support large datasets through filtering and progressive expansion.
- Large activation datasets should not need to be loaded entirely into browser memory.
- GPU resources should be managed independently of frontend sessions.

## 10.2 Reliability

- Failed experiments must not corrupt saved experiments.
- Model executions must be isolated.
- Interventions must not permanently modify baseline model weights.
- All experiments must preserve execution metadata.
- Background jobs must support failure handling and retry policies.

## 10.3 Reproducibility

Every experiment should preserve:
- Model weights or immutable model revision.
- Model configuration.
- Prompt.
- Tokenization details.
- Generation settings.
- Random seeds where applicable.
- Feature dictionary version.
- Attribution method and parameters.
- Intervention configuration.
- Relevant software versions.

## 10.4 Security

- Protect locally stored model files and research data.
- Implement access controls for shared projects.
- Avoid transmitting prompts or model data to external services without user consent.
- Clearly identify external LLM services used for automated feature labeling or research.
- Keep model execution environments isolated.
- Provide users with control over stored experiment data.

## 10.5 Scientific Transparency

The platform must distinguish between:

1. Directly measured model activations.
2. Features extracted using an interpretability model.
3. Estimated attribution values.
4. Automatically generated feature descriptions.
5. Hypotheses generated by the research agent.
6. Results observed through interventions.
7. Conclusions supported by repeated experiments.

These categories must be distinguishable in the interface and exported reports.

---

# 11. Product-Wide Success Metrics

The following metrics should be tracked throughout development.

## Level 1 Metrics

- Percentage of supported models that load successfully.
- Activation extraction success rate.
- Feature extraction success rate.
- Attribution graph generation success rate.
- Average graph generation time.
- Intervention execution success rate.
- Experiment reproducibility.
- User ability to complete the primary workflow.

## Level 2 Metrics

- Accuracy and consistency of generated feature descriptions.
- Relevance of discovered circuits.
- Percentage of hypotheses receiving useful experimental results.
- Intervention prediction accuracy.
- Percentage of investigations completed without manual backend intervention.
- Reduction in manual research steps.
- Quality of generated research reports.

## Level 3 Metrics

- Number of supported model architectures.
- Feature discovery quality.
- Cross-model comparison reliability.
- Circuit discovery quality.
- Research agent completion rate.
- Computational cost per investigation.
- Reproducibility across environments.
- Researcher adoption and usefulness.

## Product-Wide Quality Principle

The primary success metric should not be the number of graphs generated or experiments completed.

It should be the number of useful, reproducible, evidence-backed investigations the platform enables.

---

# 12. Risks and Mitigation Strategies

## Risk 1: Scientific Inaccuracy

**Problem:** Attribution graphs may produce convincing but inaccurate explanations.

**Mitigation:**
- Validate hypotheses against the original model.
- Preserve intervention evidence.
- Display uncertainty.
- Distinguish approximations from direct measurements.
- Avoid presenting generated descriptions as established facts.

## Risk 2: Model Compatibility

**Problem:** Different models require different activation extraction and interpretability methods.

**Mitigation:**
- Build model adapters.
- Standardize interfaces.
- Maintain a compatibility registry.
- Expand model support incrementally.

## Risk 3: Computational Cost

**Problem:** Model execution, feature extraction, and attribution generation can require significant GPU resources.

**Mitigation:**
- Separate GPU workers.
- Support background execution.
- Cache reusable artifacts.
- Allow configurable graph complexity.
- Prioritize local and smaller models initially.

## Risk 4: Feature Quality

**Problem:** Extracted features may be ambiguous, polysemantic, or difficult to interpret.

**Mitigation:**
- Preserve example contexts.
- Support multiple feature extraction methods.
- Track feature quality.
- Flag ambiguous features.
- Allow human corrections.

## Risk 5: Graph Complexity

**Problem:** Attribution graphs may become too large to navigate.

**Mitigation:**
- Progressive graph expansion.
- Relevance ranking.
- Clustering.
- Hierarchical visualization.
- Configurable pruning.

## Risk 6: Automation Reinforcing Incorrect Hypotheses

**Problem:** An AI research agent may generate a hypothesis, design an experiment that assumes it is correct, and incorrectly interpret the resulting evidence.

**Mitigation:**
- Require explicit hypotheses.
- Generate competing explanations.
- Define expected results before experiments.
- Preserve contradictory evidence.
- Require validation against the original model.
- Allow human review.

## Risk 7: Dependence on External Research Tools

**Problem:** Existing libraries may change, become incompatible, or stop being maintained.

**Mitigation:**
- Build modular integrations.
- Avoid hard dependencies in the application data model.
- Version external dependencies.
- Maintain abstraction layers.
- Develop internal alternatives only when justified.

---

# 13. Development Governance and Decision Gates

The project should use formal engineering checkpoints rather than making major technical decisions informally during implementation.

Each decision gate should have:

1. A clearly defined question.
2. Available alternatives.
3. Supporting technical evidence.
4. Expected implementation impact.
5. A documented decision.
6. An owner responsible for revisiting it if assumptions change.

## Critical Decisions Requiring Explicit Approval

The following decisions should not be made casually.

| Decision | Why it matters | Required stage |
|---|---|---|
| Initial model architecture | Determines early compatibility and infrastructure | Level 1, Phase 1.1 |
| Feature extraction method | Affects all downstream interpretability operations | Level 1, Phase 1.2 |
| Attribution methodology | Determines graph meaning and scientific validity | Level 1, Phase 1.3 |
| Intervention methodology | Determines whether causal experiments are meaningful | Level 1, Phase 1.4 |
| Application architecture | Affects scalability and future integrations | Level 1, Phase 1.5 |
| Graph data schema | Affects storage and visualization | Level 1, Phase 1.3 |
| Feature interpretation approach | Determines how descriptions are generated and validated | Level 2, Phase 2.1 |
| Circuit definition | Determines automated discovery methodology | Level 2, Phase 2.2 |
| Agent autonomy | Determines what the system can execute independently | Level 2, Phase 2.5 |
| Causal evidence standards | Determines how findings are classified | Level 2, Phase 2.4 |
| Model abstraction architecture | Determines how additional architectures are supported | Level 3, Phase 3.1 |
| Feature discovery methodology | Determines whether the system can reduce reliance on pretrained dictionaries | Level 3, Phase 3.2 |
| Cross-model alignment | Determines whether model comparisons are meaningful | Level 3, Phase 3.4 |
| Autonomous research boundaries | Determines the scope of independent research | Level 3, Phase 3.6 |

## Engineering Decision Documentation

For each major decision, maintain a short Architecture Decision Record (ADR) containing:

- Decision ID.
- Problem being addressed.
- Context.
- Options considered.
- Advantages and disadvantages.
- Chosen approach.
- Reasoning.
- Consequences.
- Conditions that would justify revisiting the decision.

This will prevent architectural choices from becoming undocumented assumptions.

---

# 14. Explicitly Out of Scope

The following capabilities are not required for the initial Level 1 product.

- Training foundation models from scratch.
- Supporting every neural network architecture.
- Directly inspecting proprietary models through inaccessible APIs.
- Automatically proving model reasoning.
- Fully autonomous research without human oversight.
- Building a general-purpose neural network training platform.
- Replacing existing model evaluation tools.
- Real-time interpretability for every production inference.
- Automatically identifying every internal feature.
- Guaranteeing that feature labels correspond to single human-understandable concepts.

These may become relevant in later development, but they should not distract from establishing the foundational product.

---

# 15. Initial Proof of Concept

The first implementation should be intentionally narrow.

The goal is to prove that the complete technical workflow can operate successfully before expanding the platform.

## Initial Reference Implementation

**Model:** Gemma 2 2B as a candidate reference model, subject to verification of compatible pretrained interpretability assets.

**Execution:** Local or dedicated GPU execution environment.

**Input:** A user-submitted text prompt.

**Processing:**
1. Execute the model.
2. Capture internal activations.
3. Extract interpretable features.
4. Generate an attribution graph.
5. Display the graph.
6. Allow the user to select a feature.
7. Modify the selected feature's activation.
8. Re-execute the original model.
9. Compare the results.

**Interface:** A desktop-first web application.

## Initial Demonstration Scenario

Use a factual reasoning prompt:

"Fact: the capital of the state containing Dallas is..."

The user should be able to:

1. Observe the original answer.
2. Identify geographic and relationship-related features.
3. Explore the relevant attribution graph.
4. Investigate the Texas-related representation.
5. Suppress or modify the relevant feature.
6. Execute the intervention.
7. Compare the original and modified outputs.
8. Save the experiment.

The exact observed pathway must be established experimentally rather than assumed from the example.

## Proof of Concept Acceptance Criteria

The proof of concept is successful when:

- The model executes locally or on the designated GPU worker.
- Internal activations are captured.
- Compatible pretrained features can be extracted.
- An attribution graph is generated.
- The graph is interactively explorable.
- A feature can be selected and investigated.
- A real intervention can be applied to the original model.
- The modified execution can be compared with the baseline.
- The complete experiment can be saved and reproduced.

If compatible assets are unavailable for the candidate model, model selection should be revisited before building the rest of the prototype around it.

---

# 16. Final Product Roadmap Summary

| Level | Phase | Primary Deliverable |
|---|---|---|
| **Level 1: Visualization** | 1.1 | Model integration and activation extraction |
| | 1.2 | Feature extraction and feature explorer |
| | 1.3 | Attribution engine and graph generation |
| | 1.4 | Intervention laboratory |
| | 1.5 | Complete application interface |
| | 1.6 | Validated visualization platform |
| **Level 2: Automated Research** | 2.1 | Automated feature interpretation |
| | 2.2 | Automated circuit discovery |
| | 2.3 | Automated experiment generation |
| | 2.4 | Automated causal validation |
| | 2.5 | AI research agent |
| | 2.6 | Research workspace and reporting |
| | 2.7 | Validated automated research platform |
| **Level 3: General-Purpose Engine** | 3.1 | Multi-architecture model support |
| | 3.2 | Automated feature discovery |
| | 3.3 | Advanced circuit discovery |
| | 3.4 | Cross-model mechanistic comparison |
| | 3.5 | Continuous model monitoring |
| | 3.6 | Advanced autonomous research agent |
| | 3.7 | Validated general-purpose interpretability engine |

---

# 17. Definition of the Finished Product

The ultimate product should allow a user to open an AI model, ask a question about its internal behavior, and have the platform investigate that behavior.

A user should be able to ask:

"Why did this model generate this answer?"

The system should then:

- Inspect the original model.
- Identify relevant internal features.
- Generate a computational graph.
- Highlight potentially influential pathways.
- Form competing hypotheses.
- Design experiments.
- Intervene on the original model.
- Measure the results.
- Evaluate its hypotheses.
- Generate a report with supporting evidence and limitations.

The user should not need to understand every underlying mathematical operation to use the platform.

At the same time, researchers should be able to inspect the actual numerical computations, algorithms, and experimental configurations when necessary.

**The ultimate vision is to make neural networks inspectable, experimentally testable, and substantially easier to understand.**

AI Model Debugger should become to neural networks what a debugger, profiler, and logic analyzer are to traditional software and hardware engineering.