# Faster startup for CPU ink maps in villa

A reader checking one small region can spend several seconds waiting for libraries that the model never uses. This [patch](first-map.patch) defers those imports. It works with villa's existing flat inference command, a surface-volume Zarr and the original ink_9um checkpoint. No model conversion, separate service or new option is needed.

On one Intel Core i5-9500, the first TIFF arrived **2.29–3.02 seconds earlier** across four control regions. Full invocations that wrote both layer orders took **11.2–24.1% less time**. These ranges describe medians for individual regions. The benefit is paid once per process and will be diluted in longer runs.

![Paired CPU wall times and real forward ink maps from four scrolls](evidence.png)

## Evidence

Each primary region had four paired runs in fresh processes, two A-first and two B-first. A is the original command. B uses the same code with the patch. The endpoint was elapsed time from process creation through exit, including both TIFFs. The additional first-map timer starts in the child script and stops when the first TIFF closes. No attempt was made to flush OS file caches.

| PHerc. | Output | Median seconds saved per invocation | Paired saving | Range of individual pairs | Median seconds saved to first map |
|---|---|---:|---:|---:|---:|
| 139 | 256 × 256 | 3.16 | 19.8% | 17.3–27.2% | 2.58 |
| 841 | 256 × 256 | 3.83 | 24.1% | 15.3–25.6% | 3.02 |
| 306B | 384 × 384 | 2.73 | 11.2% | 8.0–18.5% | 2.29 |
| 1447 | 384 × 384 | 2.73 | 14.0% | 13.3–25.2% | 2.33 |

Savings use the median of A − B and the median of 100 × (1 − B/A), calculated separately. The pre-set target was at least one second and 10% in at least three of the four regions, with exact outputs and no slowdown over 5% on the larger PHerc. 814 segment. All four regions passed. B was quicker in 16 of 16 pairs. Two individual PHerc. 306B runs saved less than 10%. Repeated timings of one region are technical replicates.

The PHerc. 211 pilot and the 660 × 660 PHerc. 814 size check each used one pair. Their full-run savings were 19.9% and 11.2%. They were excluded from the primary estimates. The initial trials ran an exact in-memory version of the source diff on [villa 61a1a0b](https://github.com/ScrollPrize/villa/tree/61a1a0bdab1d43d57ea4982777254d52e16b697d). The resulting module text was later checked against files patched on disk.

## Compatibility and a separate replication

The affected Python files match [villa c8f4980](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15), checked on 26 December 2026. The [two intervening commits](https://github.com/ScrollPrize/villa/compare/61a1a0bdab1d43d57ea4982777254d52e16b697d...c8f498097390750cf514c4029281f332ed863a15) changed the website and vc_reader. All 53 locally staged vesuvius Python modules match Git blob IDs at that revision. The three patched files matched the text used in the first experiment after normalizing Windows line endings. This was a check of the affected source subset. A full build and the upstream test suite were not run.

All 40 unchanged vc_reader Python modules matched. The 41st changed only in a docstring. The compiled reader was the existing build from the benchmark base. [PR 3121](https://github.com/ScrollPrize/villa/pull/3121) concerns decoded caches for 4-D channel data. This test uses local 3-D Zarr surface volumes. No claim is made about 4-D caches or a rebuilt native library.

The patch was applied with git apply in a separate source tree. Both original and patched files were then imported from disk, with no source substitution. The two repeat pairs on PHerc. 139 saved 2.49 s (10.7%) and 1.44 s (6.6%). These are additional checks, outside the primary series.

The separate 980 × 980 PHerc. 800 trial took 164.07 s in A and 122.87 s in B. The first TIFF was actually **2.17 s later** in B (65.94 vs 63.77 s). One variable-duration pair cannot establish a large-volume speedup. It is used for compatibility only. In a further PHerc. 139 run the patched model wrote both reference maps while all five optional imports were blocked.

All 86 TIFFs from the reported series, including the dependency check, matched their archived references byte for byte. The paired runs also matched before quantization by SHA-256 of the FP32 probability and weight buffers, and matched ROI metadata where applicable. These are repeated exports from **seven scrolls** using one model on one computer.

A separate CPU check on one real PHerc. 211 window passed on both source trees. The network produced identical logits under plain execution and torch.compile with the eager backend. A deliberately failing backend on the second input shape exercised the fallback on the actual first convolution. It fell back once and stayed eager. A simulated missing Triton installation triggered fallback and a normal model error propagated. This checks the compiler interface, without generating optimized kernels.

## Why the change works

Importing compiler exception classes in the inference runtime initializes PyTorch's compiler stack even when compilation is disabled. The network builder also imports Primus and DINOv2 and evaluates four guidance-only compiler decorators during module import. The patch imports exceptions on the compiled path, moves optional architectures to their use sites, and places the four decorated operations in a small module loaded on demand. It preserves the decorators and the original eager fallback.

An additional eight-process check on PHerc. 211 alternated the variants in reverse order on the second pass. Means of two runs per variant, taken immediately after model setup, are shown below. Windows private committed memory is distinct from peak physical RAM.

| Variant | Setup | Private committed |
|---|---:|---:|
| Original | 5.43 s | 626.5 MiB |
| Runtime change alone | 5.25 s | 633.0 MiB |
| Builder change alone | 4.69 s | 587.7 MiB |
| Both | 2.94 s | 516.5 MiB |

All eight first-window logits had the same SHA-256. Training, GPU execution, optimized compiler kernels, full guided architectures and other operating systems remain untested. This work measures latency and output preservation. It establishes no gain in ink accuracy or decipherment.

## Reproduce

1. Run `python check.py` with Python 3.10+ to validate package hashes and recalculate savings from [paired measurements](measurements.json). This step needs no ML environment. Recorded digests alone cannot reproduce pixels.
2. Use two clean copies of the referenced villa revision, with a working vesuvius CPU Python environment and vc_reader. Keep one unchanged. In the second copy run `git apply --check /path/to/first-map.patch`, then `git apply /path/to/first-map.patch`. The patch is relative to the monorepo root. Use the same native reader build for both arms.
3. Use the public model and Zarr locations in [cases.json](cases.json). Stage the desired scan locally and preserve its level structure, including occupancy levels. Verify the model hash. The runner never fetches data. Use a new results directory for every command.
4. From this package run the following example with paths to your local copies.

```text
python replay.py --before /A/vesuvius/src --after /B/vesuvius/src --case 139 --volume /data/139.zarr --checkpoint /models/step-075000.pth --out /results/139 --order AB BA AB BA
```

Use BA AB BA AB for 841 and 1447, AB BA AB BA for 306B. The original primary series rotated the region order 139, 841, 306B, 1447 by one position each round. For a dependency check replace the order option with `--guard-only`. This runs B with imports of timm, torchvision, torch._dynamo, torch._inductor and sympy blocked. For the large additional case select 800 with its matching volume and one AB pair.

The runner invokes the existing inference entry point in fresh interpreters. It checks the paths and hashes of the loaded modules. It requests in-memory accumulation, forbids temporary Zarr output and skips cleanup of an unused temporary directory. It records the unrounded probability and weight sums after each TIFF closes. All input and output paths supplied to the CLI are local. Repeated `--lib` and `--dll` options support isolated Python installations on Windows. The evidence was collected with Python 3.14.4, torch 2.12.1+cpu, NumPy 2.4.6, four intra-op threads, one inter-op thread and seed 42. The CLI used `--direction both --device cpu --no-compile --num-workers 0 --batch-size 1` and the recorded ROI when present. Window size was 17 × 128 × 128 with stride 64.

Compare both TIFF files, normalized ROI sidecars and FP32 sum digests in each pair. A different TIFF encoder can change file bytes across environments. The runner reports cross-machine archive matches separately and rejects any A/B discrepancy on the same machine. For a minimal manual run use the following command in each configured source tree, with a fresh output path.

```text
python -m vesuvius.ink_detection.inference.infer /data/139.zarr /models/step-075000.pth /results/new/ink.tif --direction both --device cpu --no-compile --num-workers 0 --batch-size 1 --roi 2816 3072 3840 4096
```

To check the pinned Python subset and the compiler fallback separately, use the PHerc. 211 Zarr. The simulated backend failure emits an expected warning. Each compiler check should end with a successful status and logit digest 4bcd679d96ba74414c20e9a09ef877a75fb42b37d1c0aa134e49bfe09163493a in the measured environment.

~~~text
python sources.py /A/vesuvius/src /B/vesuvius/src
python check_compiler.py --src /A/vesuvius/src --volume /data/211.zarr --checkpoint /models/step-075000.pth
python check_compiler.py --src /B/vesuvius/src --volume /data/211.zarr --checkpoint /models/step-075000.pth
~~~

## Attribution and scope

The patch adapts Vesuvius Challenge software under its [MIT notice](VILLA-LICENSE.txt). The data and [model](https://huggingface.co/scrollprize/ink_9um/blob/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-075000.pth) come from ScrollPrize. The package includes reduced previews of model outputs, no scan volumes or model weights. Software development, testing and preparation of this report used AI assistance. No independent adoption is claimed.
