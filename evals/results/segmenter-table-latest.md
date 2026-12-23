| model | image_auroc | recall | false_alarm_rate | precision | pixel_iou | hit_rate | recall@1%fa | recall@5%fa |
|---|---|---|---|---|---|---|---|---|
| control-equal-size | 0.875 | 0.606 | 0.010 | 0.992 | 0.330 | 0.549 | 0.614 | 0.702 |
| copypaste | 0.893 | 0.651 | 0.017 | 0.987 | 0.329 | 0.581 | 0.636 | 0.729 |
| copypaste+sd-lora | 0.919 | 0.724 | 0.010 | 0.993 | 0.350 | 0.646 | 0.756 | 0.788 |
| copypaste+sd-lora-s1 | 0.902 | 0.721 | 0.010 | 0.993 | 0.342 | 0.655 | 0.734 | 0.766 |
| copypaste+sd-lora-s2 | 0.912 | 0.737 | 0.020 | 0.987 | 0.348 | 0.667 | 0.680 | 0.816 |
| copypaste+sd-lora-v2 | 0.903 | 0.705 | 0.007 | 0.995 | 0.348 | 0.646 | 0.709 | 0.795 |
| copypaste-s1 | 0.865 | 0.653 | 0.017 | 0.987 | 0.339 | 0.599 | 0.591 | 0.712 |
| copypaste-s2 | 0.893 | 0.673 | 0.020 | 0.985 | 0.336 | 0.601 | 0.545 | 0.726 |

mean ± sd over seeds:
- copypaste (n=3): image_auroc 0.884±0.016, recall 0.659±0.012, false_alarm_rate 0.018±0.002, precision 0.987±0.001, pixel_iou 0.334±0.005, hit_rate 0.594±0.011, recall@1%fa 0.591±0.045, recall@5%fa 0.722±0.009
- copypaste+sd-lora (n=3): image_auroc 0.911±0.008, recall 0.727±0.009, false_alarm_rate 0.013±0.006, precision 0.991±0.004, pixel_iou 0.347±0.004, hit_rate 0.656±0.010, recall@1%fa 0.723±0.039, recall@5%fa 0.790±0.025
