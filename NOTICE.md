# Third-party code

BEAT is released under the GNU Affero General Public License v3.0 or later
(`LICENSE`). It contains code from the following projects, whose copyright and
license notices are kept in the corresponding files:

| File | Origin | License |
|---|---|---|
| `beat/backbone.py` | ResNet + FPN of REXO (radar-bbox-diffusion, Mitsubishi Electric Research Laboratories), which derives from detectron2 (Facebook, Inc.) | AGPL-3.0-or-later (MERL); Apache-2.0 (detectron2), see `LICENSES/Apache-2.0-detectron2.txt` |
| `beat/backbone.py`, class `DeformConv2d` (deformable convolution; not used by the BEAT configuration) | `radarODE_transfer/nets/backbone/dcnv2.py` of CFT-RFcardi, https://github.com/ZYY0844/CFT-RFcardi | MIT, see `LICENSES/MIT-RFcardi.txt` |
| `beat/data.py` (file listing, Gaussian input noise) | CFT-RFcardi, https://github.com/ZYY0844/CFT-RFcardi | MIT, see `LICENSES/MIT-RFcardi.txt` |
| `beat/metrics.py` (R-peak detection and MDR / Peak Error matching) | Re-implementation of the evaluation described in the RFcardi paper | — |

The radar-ECG data are not redistributed here; they are available through the
CFT-RFcardi repository.
