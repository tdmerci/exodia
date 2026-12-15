# 3.5 Chemical Interaction Mapping of Surfaces with Atomic Force Microscopy

Eric Altman, Yunus Dogan (Yale)

## Challenge

The potential energy surface describes how atoms and molecules interact with one another, governing processes such as chemical reactions, corrosion, and the formation of thin films and coatings. Mapping this surface with AFM requires measurements at many positions and distances. The response also includes contributions from the entire tip, not just the atom or molecule at its apex.

The challenge is to develop an imaging algorithm that reconstructs the quantitative tip-sample potential energy surface with as few measurements as possible and high statistical confidence. The algorithm should account for microscope dynamics and distinguish the different contributions to the interaction potential.

## Input

- A simulator that returns the microscope measurables, the cantilever resonant frequency and the quantum mechanical tunneling current, as a function of *x*, *y*, and *z* position. It includes the dynamics of the microscope and scanner.

## Expected output

- An imaging algorithm that reconstructs the tip-sample potential energy surface in the shortest possible time. The reconstruction should distinguish interactions at the tip apex from contributions of the bulk tip.

## Simulator

https://github.com/yunusedogan/TipVoxel

## Experimental dataset

https://doi.org/10.5281/zenodo.25105350

## Contacts

Eric Altman (eric.altman@yale.edu)
