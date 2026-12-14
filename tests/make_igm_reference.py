"""Produce the reference literals used by tests/test_zrange_igm.py for the IGM check.

The numbers come from eazy-py's independent implementation of Inoue+2014,
``eazy/igm.py`` class ``Inoue14`` (``full_IGM``), together with its data files
``eazy/data/LAFcoeff.txt`` and ``DLAcoeff.txt``, all fetched from the eazy-py
repository's master branch on 2026-12-14 (no release number was recorded).

Usage (paths are local copies of the three files):

    python tests/make_igm_reference.py EAZY_IGM_PY LAFcoeff.txt DLAcoeff.txt

Prints a Python list of ``(z, rest_wavelength_A, T)`` to paste into the test.
Run it under any Python with numpy; it does not import cmsne.
"""
import sys
import numpy as np

# (z, rest wavelength [A]) chosen to cover each branch of the model:
#   Lyman series LAF: regimes lobs < l(1+1.2), < l(1+4.7), beyond;  DLA series: < / >= z=2
#   Lyman continuum LAF: z<1.2, 1.2<=z<4.7 (both sub-ranges), z>=4.7 (three sub-ranges)
#   Lyman continuum DLA: z<2, z>=2 (both sub-ranges)
POINTS = [
    (1.0, 1100.0), (1.0, 800.0),                 # series Ly-alpha only / LC z<1.2, z<2
    (2.0, 1150.0), (2.0, 1000.0), (2.0, 850.0),  # series, series w/ Ly-beta, LC (z=2: DLA z>=2 branch)
    (2.0, 650.0),                                # LC LAF z in [1.2,4.7), lobs < l(1+1.2) sub-branch
    (3.5, 1180.0), (3.5, 1050.0), (3.5, 900.0), (3.5, 700.0), (3.5, 550.0),
    (5.5, 1200.0), (5.5, 1000.0), (5.5, 900.0), (5.5, 600.0), (5.5, 300.0),
]


def load_eazy(igm_py, laf, dla):
    src = open(igm_py).read()
    ns = {'np': np}
    exec(src[src.index('class Inoue14'):src.index('def sigmoid')], ns)
    cls = ns['Inoue14']
    L, D = np.loadtxt(laf, unpack=True), np.loadtxt(dla, unpack=True)

    def load(self):
        self.lam = L[1][:, None]
        self.ALAF1, self.ALAF2, self.ALAF3 = (L[k][:, None] for k in (2, 3, 4))
        self.ADLA1, self.ADLA2 = (D[k][:, None] for k in (2, 3))
        return True
    cls._load_data = load
    return cls()


if __name__ == '__main__':
    ref = load_eazy(*sys.argv[1:4])
    print('REFERENCE = [')
    for z, lr in POINTS:
        T = float(ref.full_IGM(z, np.array([lr * (1 + z)]))[0])
        print(f'    ({z}, {lr}, {T!r}),')
    print(']')
