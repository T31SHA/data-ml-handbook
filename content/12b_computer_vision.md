# Computer Vision in Depth

tagline: From pixels and receptive fields to detection, segmentation, evaluation and constrained deployment.

## Images as tensors

An image is a grid with height $H$, width $W$ and channels $C$, commonly stored as uint8 values in $[0,255]$ or floating-point values scaled to $[0,1]$. A batch is typically $N\times C\times H\times W$ in channels-first frameworks or $N\times H\times W\times C$ in channels-last APIs. Record color space, channel order, orientation metadata, resize/crop policy and normalization; train and serving preprocessing must agree.

## Convolutions and receptive fields

A 2-D convolution applies a learned kernel at each spatial location, sharing weights across the image:

$$Y_{i,j,o}=b_o+\sum_{u,v,c}K_{u,v,c,o}X_{i+u-p,j+v-p,c}.$$

For kernel size $k$, stride $s$, padding $p$ and dilation $d$, one spatial dimension transforms as

$$n_{out}=\left\lfloor\frac{n_{in}+2p-d(k-1)-1}{s}\right\rfloor+1.$$

The receptive field is the region of input that can affect a feature. Across layers, track receptive field $r_l$ and input jump $j_l$:

$$j_l=j_{l-1}s_l,\qquad r_l=r_{l-1}+(k_l-1)d_lj_{l-1},$$

starting from $r_0=j_0=1$. Pooling and strided convolutions enlarge the field while reducing spatial resolution. Too small a field misses context; too much downsampling can erase small objects.

@@code code/n20_cv_geometry.py@@
@@out code/out/n20_cv_geometry.txt@@

## Augmentation and transfer learning

Apply label-preserving transformations that reflect plausible deployment variation: crop/scale, horizontal flip where semantics allow, mild color or brightness changes, and carefully chosen blur/noise. A vertical flip may invalidate an orientation-sensitive task; aggressive crops can remove the target. Split by patient, scene, camera, video or source before augmenting to prevent near-duplicate leakage. MixUp and CutMix combine examples and labels but change the training target and require compatible loss handling.

For transfer learning, start from a pretrained backbone, replace the task head, train the head with a frozen encoder, then optionally unfreeze later blocks with a lower learning rate. Pretraining domain, input normalization and class mismatch matter. Compare against a simpler baseline and keep validation data representative of the deployment unit.

## Object detection

A detector predicts boxes and class scores. For boxes $A$ and $B$, intersection over union is

$$\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}.$$

Anchor-based detectors tile boxes at preset scales and aspect ratios; matching rules assign positives and negatives by IoU, while box regression predicts offsets. Anchor-free detectors predict centres, corners or dense box distributions without predefined anchors. Both approaches depend on assignment, class imbalance and scale coverage.

Non-maximum suppression (NMS) sorts same-class predictions by score, keeps the highest, then removes boxes with IoU above a threshold against it; repeat. Soft-NMS decays overlapping scores instead of discarding them. Class-wise versus class-agnostic suppression and the score/IoU thresholds affect crowded scenes.

Average precision (AP) integrates the precision-recall curve for a class; mean AP averages over classes and, depending on the benchmark, IoU thresholds. State the exact protocol (for example, AP at one IoU threshold versus an average across thresholds), class averaging, confidence filtering and maximum detections. A single headline mAP is not portable across protocols.

The compact example below calculates box IoU, applies greedy NMS and compares two binary masks. It illustrates mechanics rather than a full detector evaluation protocol.

@@code code/n21_cv_metrics.py@@
@@out code/out/n21_cv_metrics.txt@@

## Segmentation

Semantic segmentation assigns a class to each pixel; instance segmentation also separates object instances. For predicted foreground $P$ and reference mask $G$,

$$\operatorname{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|},\qquad \operatorname{IoU}(P,G)=\frac{|P\cap G|}{|P\cup G|}.$$

Dice emphasizes overlap and is less punitive to small objects than pixel accuracy. Report per-class scores and clarify empty-mask handling, ignore regions, threshold selection and whether averaging is per-image or global. Boundary quality may need a boundary metric as well as region overlap.

## CNNs and vision transformers

CNNs encode locality and translation-equivariant weight sharing, which often makes them data- and compute-efficient for local visual patterns. Vision transformers divide an image into patches, embed them as tokens and use self-attention to mix global information. They offer flexible global context but attention cost grows quadratically in token count in the basic form; hierarchical and windowed variants reduce this burden. With strong pretraining, transformers can perform very well, but neither family wins universally. Compare at matched data, compute, latency and resolution.

## Evaluation pitfalls

- Split at the deployment unit and time boundary; near-duplicate frames or crops across splits inflate scores.
- Audit class balance, label noise, annotation disagreement and subgroup coverage.
- Report per-class precision/recall and size or condition slices; aggregate metrics hide rare failures.
- Freeze thresholds on validation data, then evaluate once on held-out test data.
- Check calibration and operational cost when confidence scores drive human review or automated action.
- In medical, identity or safety settings, assess distribution shift and harm with domain experts; benchmark accuracy is not sufficient evidence of safety.

## Deployment

Measure the whole pipeline: decode, resize, normalization, model, postprocessing and transfer. Dynamic image sizes, batch size and CPU/GPU memory affect latency. Quantization reduces weight/activation precision and can lower model size and inference cost, but measure accuracy after calibration and on representative inputs. Export to ONNX or TensorFlow Lite only after verifying operator support, preprocessing parity and output parity against the source model. Benchmark target hardware; a smaller file does not guarantee faster inference.

## Cheat card: Vision

- Track tensor layout, color, scaling, resize policy and receptive field.
- Augment only with transformations that preserve task semantics; split before augmentation.
- Specify IoU matching, NMS and AP protocol precisely.
- Use per-class Dice/IoU and define empty-mask and averaging rules.
- Evaluate by deployment unit, subgroup and object size; export parity and target-device latency.
