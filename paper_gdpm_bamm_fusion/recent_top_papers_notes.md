# Recent Top-Conference Reading Notes for the Draft

This note records the recent papers used to shape the manuscript. It is not a
survey; it is a writing and positioning checklist for the BAMM + RDSF paper.

## Papers to Position Against

| Paper | Venue | Why it matters for this draft |
|---|---|---|
| AdaRevD: Adaptive Patch Exiting Reversible Decoder Pushes the Limit of Image Deblurring | CVPR 2024 | Recent deblurring paper; useful for writing motivation around efficient adaptive restoration. |
| MambaIR: A Simple Baseline for Image Restoration with State-Space Model | ECCV 2024 | Recent restoration baseline; useful for the "efficient restoration backbone" context. |
| When Fast Fourier Transform Meets Transformer for Image Restoration (SFHformer) | ECCV 2024 | Supports frequency/degradation-aware motivation. |
| Adapt or Perish: Adaptive Sparse Transformer with Attentive Feature Refinement for Image Restoration | CVPR 2024 | Useful for citing adaptive feature refinement in restoration. |
| MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration | CVPR 2025 | Useful for local-continuity positioning. |
| MambaIRv2: Attentive State Space Restoration | CVPR 2025 | Recent strong restoration reference. |
| Efficient Visual State Space Model for Image Deblurring | CVPR 2025 | Recent task-specific image deblurring reference. |
| AdaIR: Adaptive All-in-One Image Restoration via Frequency Mining and Modulation | ICLR 2025 | Useful for degradation/frequency modulation motivation. |

## Writing Pattern to Borrow

Use the common CVPR/ECCV style:

1. Start from a specific failure mode, not a vague "deep learning has improved" paragraph.
2. State the limitation of the baseline in concrete feature terms.
3. Introduce each module as the direct answer to one limitation.
4. Give equations for the module before implementation details.
5. Make the ablation table mirror the method decomposition.
6. Avoid claiming SOTA until verified numbers are available.

For this project, the strongest narrative is:

- Direct skip addition in NAFNet can inject blurred or misaligned shallow details.
- RDSF makes skip fusion alignment-aware and confidence-aware.
- NAFBlocks process features locally but do not explicitly encode blur direction.
- BAMM adds directional blur cues and uses them for residual modulation.

## Must-Fill Before Submission

- Full GoPro PSNR/SSIM for the final model.
- Ablations for RDSF only, BAMM only, confidence branch, suppression term, and deformable alignment.
- Runtime/MACs from the same environment used for baselines.
- Qualitative comparison images and error maps.
- Confidence/spatial-gate visualizations if they support the paper's claims.
