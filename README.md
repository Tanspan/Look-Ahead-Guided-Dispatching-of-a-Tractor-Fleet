# Look-Ahead-Guided Dispatching of a Tractor Fleet

### Distilling a Search Expert into a 1.85 KB Policy on a Fendt Telemetry Digital Twin

## Overview

An intelligent agricultural machinery dispatching framework combining a
telemetry-informed digital twin, look-ahead rollout search, and DAgger
imitation learning to produce fast, lightweight scheduling decisions.

The project investigates how expert scheduling decisions can be
transferred into a compact neural policy for coordinating tractors,
implements, and agricultural jobs.

## Key Innovations

### 1. Telemetry-Driven Agricultural Digital Twin

-   265 Fendt telemetry files comprising 13.31 GB of data.
-   Approximately 25.9 million master records and 56 telemetry channels.
-   Tractor behaviour modelled using speed, fuel consumption, GNSS
    position, and engine load.
-   Digital twin extended to represent multiple fields, tractors,
    implements, and operational conditions.

### 2. Look-Ahead Rollout Search

-   Evaluates up to 10 feasible tractor--implement--job assignments.
-   Simulates the remaining schedule for each candidate using a base
    heuristic.
-   Selects the decision with the lowest projected scheduling objective.
-   Evaluates downstream scheduling consequences rather than relying
    only on immediate assignment cost.

### 3. DAgger-Based Imitation Learning

-   Uses look-ahead search to generate expert scheduling decisions.
-   Trains the student through student-driven rollouts and expert
    corrections.
-   Aggregates expert-labelled examples over successive training rounds.
-   Distils search-based scheduling expertise into a compact neural
    policy.

### 4. Ultra-Lightweight Policy

  Metric                                Achievement
  ----------------------------------- -------------
  Trainable parameters                        1,569
  Quantized policy size                     1.85 KB
  Median decision latency                   0.81 ms
  Decision flips after quantization         6 / 300

## Performance Highlights

### Scheduling Objective Improvement

At λ = 1, compared with the tuned heuristic:

  Workload                           Improvement
  -------------------------------- -------------
  Small                                      13%
  Medium                                     28%
  Large (unseen during training)             34%

### Faster Agricultural Job Completion

Compared with the EDD-plus-cost baseline:

-   **20.5% faster** completion on medium workloads.
-   **25.6% faster** completion on large workloads.

### Robustness Across Objective Preferences

-   Evaluated five objective-weight settings: λ = 0, 0.5, 1, 2, 4.
-   Achieved statistically consistent improvements over the tuned
    heuristic across all five settings.
-   All paired 95% confidence intervals remained below zero.

### Generalization

-   Evaluated across small, medium, and large scheduling workloads.
-   Large-scale workload excluded from training.
-   Demonstrated strong performance on a previously unseen scheduling
    scale.

## Research Contributions

1.  **Search-to-Policy Distillation:** Transfers computationally
    intensive look-ahead scheduling decisions into a compact neural
    policy.
2.  **Downstream-Aware Dispatching:** Evaluates the projected impact of
    each assignment on the remaining agricultural schedule.
3.  **DAgger-Based Expert Learning:** Uses expert corrections from
    student-driven states to progressively improve policy decisions.
4.  **Telemetry-Informed Scheduling:** Connects tractor telemetry
    characteristics with a structured agricultural scheduling
    environment.
5.  **Efficient Policy Deployment:** Achieves a 1.85 KB INT8 model with
    sub-millisecond median decision latency.
6.  **Unseen-Scale Generalization:** Demonstrates strong scheduling
    performance on a larger workload excluded from training.

## Methods and Research Areas

**Methods:** PPO , Heuristic Optimization , Look-Ahead Rollout Search ,
DAgger , Imitation Learning , INT8 Quantization

**Research Areas:** Agricultural AI , Digital Twins , Intelligent
Scheduling , Reinforcement Learning , Imitation Learning , Edge AI


[Project_Presentation 1.pptx](https://github.com/user-attachments/files/36559120/Project_Presentation.1.pptx)
