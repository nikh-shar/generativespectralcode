# Sample file for running the code

File: `tpl-dhcpSym_cohort-42_hemi-L_den-32k_white.surf.gii`

This unmodified GIFTI file is the left-white surface of the dhcpSym neonatal
atlas, cohort 42. It has 32,492 vertices and 64,980 triangles. Its registration
differs from HCP adult fs_LR MSMAll, so it is kept outside the training cohort.
Follow steps 1-3 in the [main README](../../README.md) to set the paths and
install the dependencies. Then run this command from the code folder in the
same prompt window:

```bat
python -B -u run_public_sample.py ^
  --out "%CORTICAL_ROOT%\results\public_sample_01" ^
  --modes 1000
```

It converts the sample to OBJ and computes its eigenbasis and reconstruction,
using the same decomposition function as the cohort workflow. It retains the
original 32k vertices. Results are saved as OBJ, NPZ and CSV files. Full model
training requires at least eight distinct subjects; this example runs the
preprocessing stages on one public surface.

- Source: [TemplateFlow dhcpSym](https://www.templateflow.org/templates/dhcpSym/).
- [Original file](https://templateflow.s3.amazonaws.com/tpl-dhcpSym/cohort-42/tpl-dhcpSym_cohort-42_hemi-L_den-32k_white.surf.gii).
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), copied in [LICENSE.txt](LICENSE.txt).
- Downloaded: 2026-12-09. Changes: none.
- Repository/license revision: `5567be690a9a2c18e62628694af666ecfc6a243f`.

Attribution: Williams LZJ, Fitzgibbon S, Bozek J, Winkler AM, Dimitrova R,
Poppe T, Schuh A, Makropoulos A, Cupitt J, O'Muircheartaigh J, Duff EP,
Cordero-Grande L, Price AN, Hajnal JV, Rueckert D, Smith SM, Edwards AD and
Robinson EC. TemplateFlow curation: Markiewicz CJ.

Please cite the atlas and its distribution:

- Bozek et al. (2018), [doi:10.1016/j.neuroimage.2018.06.018](https://doi.org/10.1016/j.neuroimage.2018.06.018).
- Williams et al. (2023), [doi:10.1038/s41562-023-01542-8](https://doi.org/10.1038/s41562-023-01542-8).
- Ciric et al. (2022), TemplateFlow, [doi:10.1038/s41592-022-01681-2](https://doi.org/10.1038/s41592-022-01681-2).

Keep this attribution and license with redistributed copies. No endorsement
by the original authors is implied.
