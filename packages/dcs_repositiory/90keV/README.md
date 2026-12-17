# ELSEPA form factors at 90 keV

Elastic electron DCS for neutral free atoms Z = 1–55 at 90 keV kinetic energy, one `<symbol>.dat` per element, computed with ELSEPA 2020 (Salvat, Jablonski and Powell, Comput. Phys. Commun. 165, 157 (2005)). `Periodic_Table.csv` is copied from `../3.7MeV/`.

## Input

ELSEPA's defaults, written out (`EV` is the only line that differs from the 3.7 MeV benchmark below):

```
IZ      <Z>
MNUCL   3          Fermi nuclear charge distribution
NELEC   <Z>        neutral atom
MELEC   4          Dirac-Fock electron density
MUFFIN  0          free atom
IELEC  -1          electron
MEXCH   1          Furness-McCarthy exchange
MCPOL   0          no correlation-polarization
MABS    0          no absorption
IHEF    1          high-energy factorization allowed
EV      9.0E4
```

ELSEPA uses high-energy factorization only when E > 20.1 keV × Z. At 90 keV that is Z = 1–4; Z ≥ 5 are full partial-wave calculations with exchange. At 3.7 MeV every element uses the factorization, as the headers of the files in `../3.7MeV/` say.

## Checks

- The same input at 3.7 MeV reproduces every file in `../3.7MeV/` for Z = 1–55: the largest relative difference in DCS is 8.8e-5 (Z = 22), median 9e-6. Those files were likely made with an earlier ELSEPA release (different header layout).
- No convergence warnings. For I, the total cross section integrated from the DCS table agrees with ELSEPA's own value to 1.6e-5.
- First-Born check: |f(s)| at 90 keV over |f(s)| at 3.7 MeV should be γ(90 keV)/γ(3.7 MeV) = 0.1427 at equal s. H, C and F are within about 1%, S within 2%, and I falls 3.6–8.5% below it for s = 0.5–12 1/Å, as expected for a heavy atom at 90 keV where the Born approximation fails.
