# Wildlife footprint metadata — data dictionary

## File

`wildlife_footprints.csv` is a small metadata table included with this repository. It contains 100 rows and the following columns:

| Column | Meaning | Example |
|---|---|---|
| `image_path` | Relative path where an image is expected to exist | `footprints/coyote1.jpg` |
| `species` | Species label recorded in the metadata row | `Coyote` |
| `location` | Habitat/location text associated with the row | `Forest` |
| `confidence_score` | A decimal score included in the sample CSV | `0.86` |

## Important limitations

- The referenced `footprints/` image files are not present in this repository.
- The CSV alone is not an image dataset and cannot be used to train the CNN in `wildlife.ipynb`.
- The provenance and calculation method for `confidence_score` are not documented. Do not interpret these values as measured model accuracy, calibrated confidence, or verified predictions.
- Before using this metadata for research or evaluation, identify its source, verify labels against the original images, and document how each score was produced.

## Expected training data layout

The notebook expects actual image files arranged into class-named folders, for example:

```text
footprints_dataset/
├── Coyote/
│   ├── image_001.jpg
│   └── image_002.jpg
├── Elephant/
│   ├── image_001.jpg
│   └── image_002.jpg
└── Lion/
    ├── image_001.jpg
    └── image_002.jpg
```

These are illustrative folder names only. Use the classes that exist in the verified dataset.
