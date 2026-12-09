# Source code and scientific credits

The code builds on existing scripts for GIFTI conversion, common-reference
decomposition, convolutional variational autoencoder training, Gaussian-mixture
sampling and mesh evaluation. The original subject split is included.
METHODS.md explains the calculations.

Research and software references:

- CNN architecture adaptation: [ToothForge](https://arxiv.org/abs/2506.02702).
- Native SPANGY: Germanaud et al. (2012),
  [doi:10.1016/j.neuroimage.2012.07.053](https://doi.org/10.1016/j.neuroimage.2012.07.053).
- Rational spectral approximation: Güttel et al. (2015),
  [doi:10.1137/140980090](https://doi.org/10.1137/140980090), Theorem 4.1.
- Cortical surfaces and resampling spheres:
  [Human Connectome Project](https://www.humanconnectome.org/study/hcp-young-adult/)
  and [Washington University HCPpipelines](https://github.com/Washington-University/HCPpipelines).
- Surface resampling:
  [Connectome Workbench](https://www.humanconnectome.org/software/connectome-workbench).
- The triangle-intersection code uses the Möller-Trumbore segment test.

The HCP template download commands use revision
`ec7295569797d08deae36df1821bb07e40c65cea`. During verification, both downloaded
files matched the local comparison templates byte for byte. HCP resampling
spheres, subject data and third-party binaries must be obtained separately.
The public example described below is bundled with the code.

The supplied source files did not include a project license notice. This
repository adds no license or ownership claim. Dependencies and downloaded
data remain subject to their own licenses and access terms.

## Public surface example

The unmodified file in [examples/public_surface](examples/public_surface/README.md)
is the dhcpSym cohort-42 left-white 32k surface, distributed by
[TemplateFlow](https://www.templateflow.org/templates/dhcpSym/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is a neonatal
atlas example, separate from the adult HCP training inputs. Its attribution,
download source and a copy of the license are included beside the file.

- dHCP atlas: Bozek et al. (2018), [doi:10.1016/j.neuroimage.2018.06.018](https://doi.org/10.1016/j.neuroimage.2018.06.018).
- Symmetric atlas: Williams et al. (2023), [doi:10.1038/s41562-023-01542-8](https://doi.org/10.1038/s41562-023-01542-8).
- TemplateFlow: Ciric et al. (2022), [doi:10.1038/s41592-022-01681-2](https://doi.org/10.1038/s41592-022-01681-2).
