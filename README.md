# Preprocessing Mismatches Can Reverse Transfer Conclusions Across Acquisitions in DAS Microseismic Detection

Md Shokor A. Rahaman, Jafreezal Jaafar, Afroza Afrin, Md Tahmid Ashraf Chowdhury,
Mohd Safuwan Shahabudin and Irving Vitra Paputungan

**Status:** manuscript in preparation for *IEEE Transactions on Geoscience and Remote
Sensing*. The code for the target pipelines, training, evaluation and the provenance audit, the
machine-readable build specifications, the checkpoint manifest and the per-run prediction
records will be released in this repository upon publication.

## About the study

Distributed acoustic sensing (DAS) detectors trained with different objectives are often
compared on held-out acquisitions. This study isolates how the target build alone, with
model weights and tensor shapes fixed, changes such a comparison. Nine configurations of
one network, trained on one geothermal acquisition (Cape EGS Frisco-2-P), were rescored on
three Utah FORGE acquisitions. On the primary target an input audit found two mismatches:
1000 Hz samples read as 2000 Hz and zero-padded, and normalization per window rather than
per channel. Correcting both moved Mixup minus cross-entropy AUROC from -0.136 to +0.165
on 15 seed pairs, a change of +0.301 (95% interval 0.202 to 0.408). Across three targets
and two backbones the change was resolved in three of six pairs, and the contract-matched
build never reproduced the primary ranking. The study proposes no new training objective;
it recommends stating the input contract, verifying it on the arrays and rescoring under
alternative builds.

## Earlier code in this repository (superseded)

The code currently in this repository belongs to an earlier version of this work, which
proposed an uncertainty-regularized training objective (URDI). That version scored the
FORGE 3-2417 target through the original pipeline described above, before the two
mismatches were found. Its results, including the URDI results table previously shown in
this README, are superseded and should not be used or cited. The code is kept for the
record until the release described above replaces it.

## Data

- Utah FORGE 3-2417 DAS (circulation test, July 2023): DOE Geothermal Data Repository,
  [submission 1747](https://gdr.openei.org/submissions/1747).
- Utah FORGE 2019 DAS, well 78-32: [submission 1185](https://gdr.openei.org/submissions/1185);
  combined microseismic catalog: [submission 1385](https://gdr.openei.org/submissions/1385).
- Utah FORGE 2022 DAS: [submission 1393](https://gdr.openei.org/submissions/1393);
  operator's report: [submission 1423](https://gdr.openei.org/submissions/1423).
- Cape EGS Frisco-2-P: metadata at
  [doi:10.15121/2479174](https://doi.org/10.15121/2479174). The waveforms were used with
  permission from Fervo Energy and are not redistributed here.

## License

MIT (see `LICENSE`).
