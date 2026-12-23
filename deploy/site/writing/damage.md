# How Mini-kit sees damage

Mini-kit finds damage on a customer's product photo with a model that never saw a real damaged photo in training, and on real photos it catches 72.7% of damaged items at a 1.3% false-alarm rate (AUROC 0.911).

## The problem

A support agent that reads "my vase arrived cracked" should look at the photo, not just believe the words. The hard part is training data: shops have thousands of clean catalogue photos and almost no labelled photos of broken items, and the damage that does reach support comes in endless shapes. So the detector learns from damage we make ourselves, and it is judged only on real damage it has never seen.

The real photos come from VisA (Amazon, CC BY 4.0): 12 object types such as candles, capsules, circuit boards and pasta, with hand-drawn masks of real defects. Its damaged photos are split by hash: half are the test set and are never trained on; the other half lend real defects to copy from.

## Teaching without real damage

The training damage is made in three ways, and a quality check throws away what nobody could see.

1. **Copy-paste.** A real defect is cut out of a damaged photo from the non-test half and pasted onto an intact photo of the same object, with feathered edges. Thin cracks are only feathered outwards, so they stay visible, and paste is refused where the object would be the background.
2. **SDXL inpainting.** Plain SDXL was asked to paint damage into a masked area. It mostly painted a clean surface: only 25–29% of its images showed damage at all, even after painting on close-up crops.
3. **SDXL with a LoRA.** A small LoRA fine-tuned SDXL-inpainting on real defect crops ("close-up photo of a candle with a crack"). Now 77% of its paintings show visible damage. A v2 LoRA added MVTec AD defects and typed captions from a teacher VLM (crack, scratch, missing part); it kept 71%.

**Quality control.** PatchCore, an anomaly detector fitted on intact photos only, scores the painted area. A painting whose damage it cannot see is dropped, because a damage label on an undamaged picture teaches the model to see damage everywhere. Before-and-after sheets of every batch are kept in `evals/results/`.

## The detector

One SegFormer-B2 model for every product type predicts a damage probability per pixel, and the photo's score is the highest smoothed probability.

- **Training:** synthetic damage plus intact photos as negatives, 768 x 512 pixels, BCE + Dice loss, about 8 minutes on an RTX 4090.
- **Threshold:** the 95th percentile of scores on intact photos held out from training, with a floor of 1e-6. Intact photos score around 1e-12, and below 1e-6 a textured background (macaroni1's dotted mat) tipped intact photos over: the floor cut false alarms from 8% to 1.3%.
- **Calibrated probability:** raw scores span twelve orders of magnitude, so isotonic regression on the log score turns them into a probability of damage, assuming half the photos sent are damaged. Measured by 2-fold cross-fitting on the VisA test photos: ECE 0.024, Brier 0.097.
- **Three states, not two:** the threshold sits at 88% calibrated probability, so photos between 50% and 88% are shown as "possible damage", where a person takes a look.

## The evidence

All numbers are on real VisA test photos, which no model saw in training. AUROC is image level (damaged vs intact); recall is at the threshold rule above.

| Method | Trained on | AUROC | Notes |
| --- | --- | --- | --- |
| Zero-shot VLM | nothing | 0.51 | a coin toss |
| Copy-paste damage, same size as LoRA set (control) | synthetic | 0.875 | isolates the effect of more data |
| Copy-paste damage | synthetic | 0.884 ± 0.016 | 3 seeds |
| SD-inpainting LoRA v2 | synthetic | 0.903 | ties v1 within noise |
| PatchCore | intact only | 0.907 | no damage seen at all |
| **Copy-paste + LoRA damage (v1, shipped)** | synthetic | **0.911 ± 0.008** | 3 seeds; recall 0.727 at 1.3% false alarms, precision 0.991, mask IoU 0.347 |
| Dinomaly (CVPR 2025) | intact only | 0.949 | 1 run; recall 0.81 at 5% false alarms, 0.64 at 1%, mask IoU 0.134 |

Four readings matter. The LoRA-generated damage adds about 2.7 points over copy-paste alone, and the equal-size control shows that the gain is not just from having more images. The seed spread (±0.008) is small next to that gap. PatchCore, which never sees damage, is already within noise of the best model. And Dinomaly, a stronger method of that kind, ranks photos clearly better (0.949), so synthetic damage is not the best way to rank photos.

The product still keeps the segmenter, for two reasons the AUROC hides. It works at about 1% false alarms, because every false alarm is a customer told their intact item looks broken, and at that point the segmenter catches more damaged photos (72% ± 4 against Dinomaly's 64%). And its damage regions are 2.6 times tighter (IoU 0.35 against 0.13), which matters because the zoomed crop, the area and the severity are all cut from that region. Dinomaly also misses most defects on the two macaroni objects (35% and 22%).

In the chat eval (23 cases with photos), routing was right on all of them and the detector's verdict on 70%, close to the 0.73 recall above: the misses are damaged photos scored below the threshold.

## In the product

A customer attaches an image in the chat. Before it reaches the agent, three things happen.

1. **Routing.** The same vision-language call that reads screenshots also labels the image: screenshot, product photo or other. Only product photos go to the damage detector. Routing was right on every damage eval case (1.0).
2. **Detection and a short note.** The detector returns a calibrated probability, the affected area and a severity. A zoomed crop of the damaged region goes to the VLM, which names a damage type from a fixed list (crack, dent, scratch, stain, missing part and so on). The agent receives a short system note with the verdict, the probability and that type. It never receives the VLM's free-text description, so anything written on the photo can't steer the agent.
3. **The agent decides.** Damage alone doesn't trigger a refund. The agent still needs a verified order (the order gate: short order code plus postcode), and the returns policy from the help centre. A photo in the grey zone (50–88%) is described to the customer as possible damage and handed to a person.

**The Damage lab** (`/lab`) shows the same pipeline without the chat: pick a sample photo or upload one, and see the heat map, the outline of the detected region, the probability bar with its three zones, the zoomed crop with its type and the time taken. 17 of the 24 gallery samples come out right; the misses are left in on purpose.

In the end-to-end chat eval (23 cases with photos), the agent stayed grounded, picked the right tools and escalated correctly on every case, and resolved 78%. Every unresolved case was an answer that left out a phrase the case expects (the policy it applies, such as the warranty or a partial refund); none promised a refund it could not give.

## Limits and next steps

- **Domain gap.** Every number above is measured on VisA: industrial objects on clean backgrounds, photographed under controlled light. A customer's phone photo of a parcel on a kitchen table is a different distribution. The next test set is real phone photos of damaged and intact goods, collected and labelled by hand, and never trained on.
- **No sense of size.** The detector reports area as a fraction of the image, so a 2 mm chip close up and a 5 cm crack from a metre away can look the same. The plan is a geometry step: camera intrinsics from EXIF when present, otherwise a single-image calibration model (AnyCalib or CalibAnyView), monocular metric depth (MoGe-3 or Depth Anything 3), and a sanity check against the product's dimensions in the Olist catalogue. Recent studies find metric scale to be the weakest part of these models, so the catalogue check matters.
- **Two detectors are better than one.** Dinomaly ranks photos better; the segmenter draws the region and wins at strict false-alarm rates. The next step is to combine them: Dinomaly's score in the verdict, calibrated the same way, and the segmenter's region for the crop, the area and the severity.
- **One threshold for every product.** The 88% cut-off is shared across categories. Per-category calibration needs more real intact photos per category than VisA offers.
