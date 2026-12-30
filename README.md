# Checking simulation calculations

<!-- navigation -->
[Interactive case study](https://javidgaffar.com/#blas) · [Full portfolio PDF](https://javidgaffar.com/Javid-Gaffar-Engineering-Portfolio.pdf) · [All eight projects](https://github.com/javidgaffar)
<!-- /navigation -->

In a worked example, rotating (3, 4, 0) through +90° about Z gives (−4, 3, 0). A transpose error would preserve length but reverse the direction.

[Portfolio pages 40–42](https://javidgaffar.com/Javid-Gaffar-Engineering-Portfolio.pdf#page=40) · [Standalone study](study.pdf) · [Numerical discrepancies](error.csv)

![Matrix products | CBLAS verification](assets/technical/blas.png)

## Reading the data

Build the original exercise with a C++ compiler and CBLAS, for example g++ -O2 42.cpp -lopenblas -o check42. The separate NumPy check uses seed 42. Exact round-off depends on the numerical libraries.

## Scope and limitations

A numerical agreement test alone says nothing about parallel speedup. The Python reproduction and original C++ exercise use separate inputs.

## Reproduce the check

Compare two matrix products and check the direction and magnitude of rotated load vectors.

Run from the repository root with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python verify.py
```

## Supporting material

- [blas (png)](assets/blas.png)
