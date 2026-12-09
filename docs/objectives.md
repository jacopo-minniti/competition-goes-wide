# Research objectives

We study how width changes learning when features compete in a shared representation. Our main comparison is between widths that can achieve the same reconstruction. The current toy model provides a controlled setting for measuring how signed overlap, co-occurrence, and exposure history affect learning. Additional mechanisms may become central as we vary these conditions. [Model and planned controls](modeling.md)

## 1. Acquisition

How does width change what an exposure teaches the model? Measure the rare feature's available supervision and immediate improvement at comparable starting fidelity. Current evidence covers suppression by earlier false-positive correction and a separate encoder-gradient effect even when the focal gate is open. The next comparisons vary geometry and co-occurrence and test the gap at a shared attainable optimum. [Acquisition experiments](experiments/acquisition.md) · [Width law](theory/false-positive-width-law.md) · [Sparse training limit](theory/sparse-competition.md)

## 2. Retention

How does width change what survives until a feature next appears? Match the immediate improvement across widths, then compare the remaining improvement and false-output error at the same gap length. Study how the answer depends on the background and how the previous exposure changed the model. [Absence update](theory/retention.md) · [Matched retention](experiments/retention.md)
