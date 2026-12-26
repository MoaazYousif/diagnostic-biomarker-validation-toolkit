# Examples

`synthetic_example.csv` is **simulated data for software demonstration
only**. It is not clinical data, is not derived from any patient cohort, and
no conclusion about any real biomarker or model may be drawn from it. Every
row is labelled `SYNTHETIC_EXAMPLE_NOT_CLINICAL_DATA` in its `data_source`
column, and its `subgroup` values (`synthetic_site_a` / `synthetic_site_b`)
do not correspond to any real site or population.

Regenerate it deterministically with:

```bash
dbv-validate --generate-example examples/synthetic_example.csv
```

Then run the full validation battery on it:

```bash
dbv-validate examples/synthetic_example.csv \
    --outdir results --prevalence 0.05 --subgroup subgroup
```
