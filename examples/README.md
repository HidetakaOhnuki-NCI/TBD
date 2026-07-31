# Example files

`example_retina_annotated.png` is a reduced, metadata-free, documentation-only
image that illustrates concentric annotations. It is not an analysis input
because its colored overlays would alter channel segmentation.

`example_annotation.json` demonstrates the annotation schema and coordinates
corresponding to the reduced display image. Its `documentation_only` flag
causes the validation command to reject it as an analysis input.

`example_results.csv` contains illustrative values created solely to exercise
the plotting command. The values are not experimental measurements and must
not be used for biological interpretation.
