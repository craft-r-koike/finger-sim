# OpenHands • Right index finger

The bone data in `index.npz` are adapted from [OpenHands, version 2024-07](https://github.com/abel-research/OpenHands/blob/576d5908a453a51f26999f6ec6ecbfb3fba97ee6/version-2024-07/mean_Index.stl) by T. A. Munyebvu, C. D. Metcalf, C. B. Burson Thomas, D. Warwick, C. Everitt, L. King, A. Darekar, M. Browne, M. O. W. Heller and A. S. Dickinson (2024), [OpenHands: An Open-Source Statistical Shape Model of the Finger Bones](https://doi.org/10.1007/s10439-024-03560-7), Annals of Biomedical Engineering. [Original repository and acknowledgements](https://github.com/abel-research/OpenHands).

The original and adapted bone data are licensed under [Creative Commons Attribution-ShareAlike 4.0 International](CC-BY-SA-4.0.txt). The adaptation welds duplicate STL vertices, reorders axes (Z,X,Y), and translates the three phalanges together to a fitted PIP hinge. The distal phalanx is used in the two-joint drive. There is no rescaling, smoothing, or reshaping. Joint axes, attachments, tissue and load assumptions were added by this project. OpenHands provides the CT-derived mean bone shape of ten right hands.

To reproduce the archive from the above revision, run

```sh
python tools/import-openhands.py /path/to/OpenHands/version-2024-07/mean_Index.stl src/fingersim/fem/pip/data/index.npz
```
